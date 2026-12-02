import argparse
import subprocess
import sys
import time
import joblib
import numpy as np
import pandas as pd
import torch

from config import (
    BASE_DIR,
    MODELOS_DIR,
    MODELO_CANONICO,
    RESULTADOS_DIR,
    SEED,
    TOP_K,
    EMB_DIM,
    HIDDEN_DIM,
    DROPOUT,
    LR,
    EPOCHS,
    COLD_DROPOUT,
)
from recomendacion_popularidad import calcular_popularidad_train
from svd import entrenar_svd, evaluar_svd
from red_neuronal import (
    TwoTowerBPR,
    preparar_datos,
    entrenar_una_corrida,
    evaluar,
    contar_parametros,
    buscar_hiperparametros,
    DEVICE,
)


def evaluar_popularidad_top_k(ranking_pop, train_user_items, test_user_items, n_items, k=10):
    """Evalúa Popularidad como matriz de scores replicada."""
    usuarios_eval = sorted(test_user_items.keys())
    scores_pop = np.tile(np.asarray(ranking_pop, dtype=float), (max(usuarios_eval) + 1, 1))
    res = evaluar(scores_pop, test_user_items, train_user_items, k=k)
    return {
        "K": k,
        "Precision@K": round(float(res[f"Precision@{k}"]), 4),
        "Recall@K": round(float(res[f"Recall@{k}"]), 4),
        "NDCG@K": round(float(res[f"NDCG@{k}"]), 4),
        "Cobertura_Catalogo": round(float(res["Cobertura"]), 4),
    }


def ejecutar_script(nombre_script: str, extra_args=None):
    """Ejecuta un script hermano dentro de Modulo_3/ en su propio proceso."""
    ruta_script = BASE_DIR / nombre_script
    cmd = [sys.executable, str(ruta_script)] + (extra_args or [])
    print(f"\n>>> Ejecutando: {' '.join(cmd)}")
    subprocess.run(cmd, cwd=str(BASE_DIR), check=True)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Orquestador del Sistema de Recomendación de Destinos de Viaje (Módulo 3)."
    )
    parser.add_argument(
        "--pasos",
        nargs="+",
        default=["modelos"],
        choices=["descriptivo", "modelos", "busqueda", "semillas", "negocio", "figuras", "todo"],
        help="Pasos del pipeline a ejecutar (default: modelos). Usa 'todo' para correr todo el módulo en orden.",
    )
    parser.add_argument(
        "--modelo",
        type=str,
        default="todos",
        choices=["popularidad", "svd", "red_neuronal", "todos"],
        help="Modelo a ejecutar en el paso 'modelos' (default: todos).",
    )
    parser.add_argument("--k", type=int, default=TOP_K, help=f"Número de recomendaciones Top-K (default: {TOP_K}).")
    parser.add_argument("--emb_dim", type=int, default=EMB_DIM, help=f"Dimensión de embeddings (default: {EMB_DIM}).")
    parser.add_argument("--hidden_dim", type=int, default=HIDDEN_DIM, help=f"Unidades ocultas MLP (default: {HIDDEN_DIM}).")
    parser.add_argument("--dropout", type=float, default=DROPOUT, help=f"Tasa de dropout (default: {DROPOUT}).")
    parser.add_argument("--lr", type=float, default=LR, help=f"Tasa de aprendizaje (default: {LR}).")
    parser.add_argument("--epochs", type=int, default=EPOCHS, help=f"Épocas máximas (default: {EPOCHS}).")
    parser.add_argument("--seed", type=int, default=SEED, help=f"Semilla aleatoria (default: {SEED}).")
    parser.add_argument(
        "--buscar_hp",
        action="store_true",
        help="Ejecuta búsqueda de hiperparámetros en validación antes de entrenar.",
    )
    parser.add_argument(
        "--reentrenar",
        action="store_true",
        help="Sobrescribe los archivos guardados en modelos/ si ya existen.",
    )
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Usa 5 semillas en lugar de 30 en el paso 'semillas'.",
    )
    return parser.parse_args()


def ejecutar_paso_modelos(args):
    print(
        f"\n[CONFIGURACIÓN CLI] Modelo: {args.modelo} | K: {args.k} | "
        f"emb_dim: {args.emb_dim} | hidden_dim: {args.hidden_dim} | "
        f"dropout: {args.dropout} | lr: {args.lr} | epochs: {args.epochs} | "
        f"seed: {args.seed} | reentrenar: {args.reentrenar}"
    )

    datos = preparar_datos()
    resumen_comparativo = []

    if args.buscar_hp:
        buscar_hiperparametros(datos, seed=args.seed)

    # 1. POPULARIDAD
    if args.modelo in ("popularidad", "todos"):
        t0 = time.time()
        ranking_pop = calcular_popularidad_train(datos["train_df"], datos["n_items"])
        res_pop = evaluar_popularidad_top_k(
            ranking_pop,
            datos["train_user_items"],
            datos["test_user_items"],
            datos["n_items"],
            k=args.k,
        )
        ruta_pop = MODELOS_DIR / "popularidad_scores.joblib"
        if not ruta_pop.exists() or args.reentrenar:
            joblib.dump(np.asarray(ranking_pop, dtype=float), ruta_pop)

        res_pop["Modelo"] = "Popularidad"
        res_pop["Parametros"] = 0
        res_pop["Tiempo_s"] = round(time.time() - t0, 3)
        resumen_comparativo.append(res_pop)

    # 2. SVD
    if args.modelo in ("svd", "todos"):
        t0 = time.time()
        svd_model, scores_matrix = entrenar_svd(
            datos["train_df"], datos["n_users"], datos["n_items"], n_components=args.emb_dim
        )
        res_svd = evaluar_svd(
            scores_matrix, datos["train_user_items"], datos["test_user_items"], datos["n_items"], k=args.k
        )
        ruta_svd = MODELOS_DIR / "modelo_svd.joblib"
        if not ruta_svd.exists() or args.reentrenar:
            joblib.dump({"model": svd_model, "scores_matrix": scores_matrix}, ruta_svd)

        params_svd = (datos["n_users"] + datos["n_items"]) * svd_model.n_components
        res_svd["Modelo"] = f"SVD (dim={args.emb_dim})"
        res_svd["Parametros"] = int(params_svd)
        res_svd["Tiempo_s"] = round(time.time() - t0, 3)
        resumen_comparativo.append(res_svd)

    # 3. RED NEURONAL TWO-TOWER BPR
    if args.modelo in ("red_neuronal", "todos"):
        uf = torch.tensor(datos["user_features"], dtype=torch.float32, device=DEVICE)
        itf = torch.tensor(datos["item_features"], dtype=torch.float32, device=DEVICE)

        t0 = time.time()
        if MODELO_CANONICO.exists() and not args.reentrenar:
            print(f"\n[INFO] Cargando modelo guardado en {MODELO_CANONICO} (usa --reentrenar para reentrenar y sobrescribir).")
            ckpt = torch.load(MODELO_CANONICO, map_location=DEVICE, weights_only=False)
            model = TwoTowerBPR(
                datos["n_users"],
                datos["n_items"],
                uf.shape[1],
                itf.shape[1],
                emb_dim=ckpt.get("emb_dim", args.emb_dim),
                hidden_dim=ckpt.get("hidden_dim", args.hidden_dim),
                dropout=ckpt.get("dropout", args.dropout),
                cold_dropout=ckpt.get("cold_dropout", COLD_DROPOUT),
            ).to(DEVICE)
            model.load_state_dict(ckpt["state_dict"])
            mejor_val_ndcg = ckpt.get("best_validation_ndcg", 0.0)
            mejor_epoca = ckpt.get("best_epoch", 0)
        else:
            model, _, mejor_val_ndcg, mejor_epoca = entrenar_una_corrida(
                datos,
                seed=args.seed,
                emb_dim=args.emb_dim,
                hidden_dim=args.hidden_dim,
                lr=args.lr,
                dropout=args.dropout,
                epochs=args.epochs,
                verbose=True,
            )

        tiempo_nn = round(time.time() - t0, 3)

        model.eval()
        with torch.no_grad():
            scores_nn = model.score_all(uf, itf).detach().cpu().numpy()
            all_u_vec = model.encode_user(torch.arange(datos["n_users"], device=DEVICE), uf).detach().cpu().numpy()
            all_i_vec = model.encode_item(torch.arange(datos["n_items"], device=DEVICE), itf).detach().cpu().numpy()

        metricas_nn = evaluar(scores_nn, datos["test_user_items"], datos["train_user_items"], k=args.k)
        params_nn = contar_parametros(model)

        resumen_comparativo.append({
            "Modelo": f"TwoTower_BPR (dim={args.emb_dim}, lr={args.lr})",
            "K": args.k,
            "Precision@K": round(metricas_nn[f"Precision@{args.k}"], 4),
            "Recall@K": round(metricas_nn[f"Recall@{args.k}"], 4),
            "NDCG@K": round(metricas_nn[f"NDCG@{args.k}"], 4),
            "Cobertura_Catalogo": round(metricas_nn["Cobertura"], 4),
            "Parametros": params_nn,
            "Tiempo_s": tiempo_nn,
        })

        if not MODELO_CANONICO.exists() or args.reentrenar:
            checkpoint = {
                "state_dict": model.state_dict(),
                "n_users": datos["n_users"],
                "n_items": datos["n_items"],
                "user_feature_dim": uf.shape[1],
                "item_feature_dim": itf.shape[1],
                "emb_dim": args.emb_dim,
                "hidden_dim": args.hidden_dim,
                "dropout": args.dropout,
                "cold_dropout": COLD_DROPOUT,
                "parametros_entrenables": params_nn,
                "best_validation_ndcg": mejor_val_ndcg,
                "best_epoch": mejor_epoca,
                "all_scores": scores_nn,
                "all_u_vec": all_u_vec,
                "all_i_vec": all_i_vec,
            }
            torch.save(checkpoint, MODELO_CANONICO)
            print(f"\n[OK] Checkpoint canónico guardado en: {MODELO_CANONICO}")

    df_res = pd.DataFrame(resumen_comparativo)[
        ["Modelo", "K", "Precision@K", "Recall@K", "NDCG@K", "Cobertura_Catalogo", "Parametros", "Tiempo_s"]
    ]
    print("\n=== RESULTADOS DE EVALUACIÓN COMPARATIVA ===")
    print(df_res.to_string(index=False))

    salida_csv = RESULTADOS_DIR / f"evaluacion_{args.modelo}_k{args.k}.csv"
    df_res.to_csv(salida_csv, index=False)
    print(f"\nMétricas exportadas en: {salida_csv}")


def main():
    args = parse_args()
    pasos = (
        ["descriptivo", "modelos", "busqueda", "semillas", "negocio", "figuras"]
        if "todo" in args.pasos
        else args.pasos
    )

    if "descriptivo" in pasos:
        ejecutar_script("analisis_descriptivo.py")

    if "modelos" in pasos:
        ejecutar_paso_modelos(args)

    if "busqueda" in pasos:
        extra = ["--reentrenar"] if args.reentrenar else []
        ejecutar_script("red_neuronal.py", extra)

    if "semillas" in pasos:
        extra = ["--demo"] if args.demo else []
        ejecutar_script("comparar.py", extra)

    if "negocio" in pasos:
        ejecutar_script("negocio.py")

    if "figuras" in pasos:
        ejecutar_script("arquitectura_diagrama.py")
        ejecutar_script("figuras_modulo3.py")


if __name__ == "__main__":
    main()
