import argparse
import time
import numpy as np
import pandas as pd
import torch

from config import MODELOS_DIR, RESULTADOS_DIR, SEED
from recomendacion_popularidad import calcular_popularidad_train, recomendar_popularidad
from svd import entrenar_svd, evaluar_svd
from red_neuronal import (
    preparar_datos,
    entrenar_una_corrida,
    evaluar,
    contar_parametros,
    buscar_hiperparametros,
    DEVICE,
    HIDDEN_DIM,
    DROPOUT,
    COLD_DROPOUT,
)


def evaluar_popularidad_top_k(ranking_pop, train_user_items, test_user_items, n_items, k=10):
    """Evalúa Popularidad como matriz de scores replicada (compatible con evaluar() de red_neuronal)."""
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


def parse_args():
    parser = argparse.ArgumentParser(
        description="Orquestador del Sistema de Recomendación de Destinos de Viaje (Módulo 3)."
    )
    parser.add_argument(
        "--modelo",
        type=str,
        default="todos",
        choices=["popularidad", "svd", "red_neuronal", "todos"],
        help="Modelo a ejecutar: 'popularidad', 'svd', 'red_neuronal' o 'todos'.",
    )
    parser.add_argument("--k", type=int, default=10, help="Número de recomendaciones Top-K (default: 10).")
    parser.add_argument("--emb_dim", type=int, default=32, help="Dimensión de embeddings/componentes (default: 32).")
    parser.add_argument("--hidden_dim", type=int, default=HIDDEN_DIM, help="Unidades ocultas MLP (default: 64).")
    parser.add_argument("--dropout", type=float, default=DROPOUT, help="Tasa de dropout (default: 0.25).")
    parser.add_argument("--lr", type=float, default=0.001, help="Tasa de aprendizaje (default: 0.001).")
    parser.add_argument("--epochs", type=int, default=40, help="Épocas máximas (default: 40).")
    parser.add_argument("--seed", type=int, default=SEED, help="Semilla aleatoria (default: 42).")
    parser.add_argument(
        "--buscar_hp",
        action="store_true",
        help="Ejecuta búsqueda de hiperparámetros en validación antes de entrenar.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    print(
        f"\n[CONFIGURACIÓN CLI] Modelo: {args.modelo} | K: {args.k} | "
        f"emb_dim: {args.emb_dim} | hidden_dim: {args.hidden_dim} | "
        f"dropout: {args.dropout} | lr: {args.lr} | epochs: {args.epochs} | seed: {args.seed}"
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
        params_svd = (datos["n_users"] + datos["n_items"]) * svd_model.n_components
        res_svd["Modelo"] = f"SVD (dim={args.emb_dim})"
        res_svd["Parametros"] = int(params_svd)
        res_svd["Tiempo_s"] = round(time.time() - t0, 3)
        resumen_comparativo.append(res_svd)

    # 3. RED NEURONAL TWO-TOWER BPR
    if args.modelo in ("red_neuronal", "todos"):
        t0 = time.time()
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

        uf = torch.tensor(datos["user_features"], dtype=torch.float32, device=DEVICE)
        itf = torch.tensor(datos["item_features"], dtype=torch.float32, device=DEVICE)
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

        # CAMBIO: checkpoint completo + alias canónico para figuras_modulo3.py y negocio.py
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

        ruta_versionada = MODELOS_DIR / f"modelo_twotower_emb{args.emb_dim}_lr{args.lr}.pt"
        ruta_canonica = MODELOS_DIR / "modelo_twotower_bpr.pt"

        torch.save(checkpoint, ruta_versionada)
        torch.save(checkpoint, ruta_canonica)

        print(f"\n[OK] Checkpoint versionado guardado en: {ruta_versionada}")
        print(f"[OK] Checkpoint canónico guardado en:    {ruta_canonica}")
        print("[OK] figuras_modulo3.py y negocio.py podrán cargar este modelo sin importar el orden de ejecución.")

    # RESUMEN COMPARATIVO
    df_res = pd.DataFrame(resumen_comparativo)[
        ["Modelo", "K", "Precision@K", "Recall@K", "NDCG@K", "Cobertura_Catalogo", "Parametros", "Tiempo_s"]
    ]
    print("\n=== RESULTADOS DE EVALUACIÓN COMPARATIVA ===")
    print(df_res.to_string(index=False))

    salida_csv = RESULTADOS_DIR / f"evaluacion_{args.modelo}_k{args.k}.csv"
    df_res.to_csv(salida_csv, index=False)
    print(f"\nMétricas exportadas en: {salida_csv}")


if __name__ == "__main__":
    main()