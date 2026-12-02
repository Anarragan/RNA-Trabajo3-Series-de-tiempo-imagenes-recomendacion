import time
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.decomposition import TruncatedSVD
import torch
import torch.nn as nn

from config import RESULTADOS_DIR
from preparacion_datos import cargar_y_particionar
from preprocesamiento import preprocesar_features
from recomendacion_popularidad import calcular_popularidad_train, recomendar_popularidad
from svd import recomendar_svd
from red_neuronal import TwoTowerBPR, bpr_loss, EMB_DIM, NUM_NEGATIVOS, BATCH_SIZE, EPOCHS, LR, WEIGHT_DECAY
from metricas import ndcg_at_k

NUM_SEMILLAS = 30
NUM_SEMILLAS_DEMO = 5
SEMILLA_INICIAL = 42
K_EVAL = 10


def particionar_con_semilla(inter_unicas: pd.DataFrame, seed: int):
    """Genera una partición Leave-One-Out estratificada por usuario usando la semilla dada."""
    positivos = inter_unicas[inter_unicas["Rating"] >= 3].copy()
    train_rows, val_rows, test_rows = [], [], []

    for u_idx, group in positivos.groupby("u_idx"):
        group = group.sample(frac=1.0, random_state=seed + int(u_idx))
        if len(group) >= 3:
            test_rows.append(group.iloc[0:1])
            val_rows.append(group.iloc[1:2])
            train_rows.append(group.iloc[2:])
        elif len(group) == 2:
            test_rows.append(group.iloc[0:1])
            train_rows.append(group.iloc[1:])
        else:
            train_rows.append(group)

    train_df = pd.concat(train_rows, ignore_index=True)
    test_df = pd.concat(test_rows, ignore_index=True)

    train_user_items = train_df.groupby("u_idx")["i_idx"].apply(set).to_dict()
    test_user_items = test_df.groupby("u_idx")["i_idx"].apply(set).to_dict()
    return train_df, train_user_items, test_user_items


def evaluar_ndcg_promedio(recomendaciones_por_usuario: dict, test_user_items: dict, k: int = K_EVAL) -> float:
    """Calcula el NDCG@K promedio sobre los usuarios de evaluación."""
    valores = [
        ndcg_at_k(recomendaciones_por_usuario[u], relevantes, k=k)
        for u, relevantes in test_user_items.items()
        if len(relevantes) > 0
    ]
    return float(np.mean(valores)) if valores else 0.0


def entrenar_evaluar_nn_rapido(
    train_df: pd.DataFrame,
    train_user_items: dict,
    test_user_items: dict,
    u_feat_t: torch.Tensor,
    i_feat_t: torch.Tensor,
    n_users: int,
    n_items: int,
    seed: int,
) -> float:
    """Entrena la red Two-Tower con BPR vectorizado por semilla y devuelve NDCG@10 en test."""
    np.random.seed(seed)
    torch.manual_seed(seed)

    pop_counts = np.zeros(n_items, dtype=np.float32)
    for i_idx in train_df["i_idx"]:
        pop_counts[i_idx] += 1.0
    pop_probs = np.power(pop_counts + 1.0, 0.75)
    pop_probs /= pop_probs.sum()

    model = TwoTowerBPR(n_users, n_items, u_feat_t.shape[1], i_feat_t.shape[1], emb_dim=EMB_DIM)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)

    u_arr = torch.tensor(train_df["u_idx"].values, dtype=torch.long)
    p_arr = torch.tensor(train_df["i_idx"].values, dtype=torch.long)
    n_train = len(u_arr)

    for _ in range(EPOCHS):
        model.train()
        perm = torch.randperm(n_train)
        neg_samples = torch.tensor(
            np.random.choice(n_items, size=(n_train, NUM_NEGATIVOS), p=pop_probs),
            dtype=torch.long,
        )
        for start in range(0, n_train, BATCH_SIZE):
            idx = perm[start : start + BATCH_SIZE]
            ub, pb, nb = u_arr[idx], p_arr[idx], neg_samples[idx]

            optimizer.zero_grad()
            pos_s, neg_s = model(ub, pb, nb, u_feat_t, i_feat_t)
            loss = bpr_loss(pos_s, neg_s)
            loss.backward()
            optimizer.step()

    model.eval()
    with torch.no_grad():
        all_u = model.encode_user(torch.arange(n_users), u_feat_t).numpy()
        all_i = model.encode_item(torch.arange(n_items), i_feat_t).numpy()

    recs_nn = {}
    for u in test_user_items.keys():
        scores = all_u[u] @ all_i.T
        scores[list(train_user_items.get(u, set()))] = -np.inf
        recs_nn[u] = np.argsort(scores)[::-1][:K_EVAL].tolist()

    return evaluar_ndcg_promedio(recs_nn, test_user_items, k=K_EVAL)


def generar_boxplot(df_semillas: pd.DataFrame, ruta_salida, n_semillas: int):
    """Genera y guarda el diagrama de caja comparando la distribución de NDCG@10 entre modelos."""
    modelos = ["Popularidad", "SVD", "TwoTower_BPR"]
    etiquetas = ["Popularidad\n(Baseline)", "SVD\n(Filtrado Colaborativo)", "Two-Tower BPR\n(Red Neuronal Híbrida)"]
    datos_caja = [df_semillas[m].values for m in modelos]
    colores = ["#95a5a6", "#3498db", "#2ecc71"]

    fig, ax = plt.subplots(figsize=(9, 5.5), dpi=150)
    bp = ax.boxplot(
        datos_caja,
        tick_labels=etiquetas,
        patch_artist=True,
        widths=0.45,
        showmeans=True,
        meanprops={"marker": "D", "markerfacecolor": "white", "markeredgecolor": "#2c3e50", "markersize": 6},
        medianprops={"color": "#1a252f", "linewidth": 2},
    )

    for patch, color in zip(bp["boxes"], colores):
        patch.set_facecolor(color)
        patch.set_alpha(0.75)

    rng = np.random.default_rng(42)
    for idx, vals in enumerate(datos_caja, start=1):
        jitter = rng.normal(loc=idx, scale=0.05, size=len(vals))
        ax.scatter(jitter, vals, color="#2c3e50", alpha=0.45, s=18, zorder=3)

    ax.set_title(f"Distribución de NDCG@10 en {n_semillas} semillas aleatorias por modelo", fontsize=13, fontweight="bold", pad=12)
    ax.set_ylabel("NDCG@10 (Conjunto de Prueba)", fontsize=11)
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.tight_layout()
    plt.savefig(ruta_salida, bbox_inches="tight")
    plt.close(fig)


def ejecutar_comparacion_30_semillas(demo: bool = False):
    num_semillas = NUM_SEMILLAS_DEMO if demo else NUM_SEMILLAS
    t0 = time.time()
    datos_base = cargar_y_particionar()
    prep_base = preprocesar_features(datos_base)

    n_users = datos_base["n_users"]
    n_items = datos_base["n_items"]

    if "inter" in datos_base and isinstance(datos_base["inter"], pd.DataFrame):
        inter_unicas = datos_base["inter"].drop_duplicates(subset=["u_idx", "i_idx"]).copy()
    else:
        partes = [
            datos_base[k]
            for k in ("train_df", "val_df", "test_df", "train", "val", "validacion", "test", "prueba")
            if k in datos_base and isinstance(datos_base[k], pd.DataFrame)
        ]
        if not partes:
            raise KeyError(f"Claves disponibles en datos_base: {list(datos_base.keys())}")
        inter_unicas = pd.concat(partes, ignore_index=True).drop_duplicates(subset=["u_idx", "i_idx"])

    u_feat_t = torch.tensor(prep_base["user_features"], dtype=torch.float32)
    i_feat_t = torch.tensor(prep_base["item_features"], dtype=torch.float32)

    registros = []
    print(f"\n=== EJECUTANDO COMPARACIÓN MULTI-SEMILLA ({num_semillas} SEMILLAS) ===")

    for i in range(num_semillas):
        seed = SEMILLA_INICIAL + i
        train_df, train_user_items, test_user_items = particionar_con_semilla(inter_unicas, seed)

        # 1. Popularidad
        ranking_pop = calcular_popularidad_train(train_df, n_items)
        recs_pop = {
            u: recomendar_popularidad(u, ranking_pop, train_user_items, k=K_EVAL, filtrar_vistos=True)
            for u in test_user_items.keys()
        }
        ndcg_pop = evaluar_ndcg_promedio(recs_pop, test_user_items, k=K_EVAL)

        # 2. SVD
        R_train = np.zeros((n_users, n_items), dtype=np.float32)
        for row in train_df.itertuples():
            R_train[row.u_idx, row.i_idx] = float(row.Rating)
        svd = TruncatedSVD(n_components=EMB_DIM, random_state=seed)
        scores_svd = svd.fit_transform(R_train) @ svd.components_
        recs_svd = {
            u: recomendar_svd(u, scores_svd, train_user_items, k=K_EVAL, filtrar_vistos=True)
            for u in test_user_items.keys()
        }
        ndcg_svd = evaluar_ndcg_promedio(recs_svd, test_user_items, k=K_EVAL)

        # 3. Red Neuronal Two-Tower BPR
        ndcg_nn = entrenar_evaluar_nn_rapido(
            train_df, train_user_items, test_user_items, u_feat_t, i_feat_t, n_users, n_items, seed
        )

        registros.append(
            {
                "Semilla": seed,
                "Popularidad": ndcg_pop,
                "SVD": ndcg_svd,
                "TwoTower_BPR": ndcg_nn,
            }
        )

        if (i + 1) % 5 == 0 or i == 0:
            print(
                f"Progreso [{i + 1:2d}/{num_semillas}] (seed={seed}) | "
                f"Pop: {ndcg_pop:.4f} | SVD: {ndcg_svd:.4f} | TwoTower: {ndcg_nn:.4f}"
            )

    df_semillas = pd.DataFrame(registros)

    # Resumen estadístico por modelo
    resumen = []
    for modelo in ["Popularidad", "SVD", "TwoTower_BPR"]:
        serie = df_semillas[modelo]
        resumen.append(
            {
                "Modelo": modelo,
                "Media_NDCG@10": round(float(serie.mean()), 4),
                "Std_NDCG@10": round(float(serie.std(ddof=1)), 4),
                "Mejor_NDCG@10": round(float(serie.max()), 4),
                "Peor_NDCG@10": round(float(serie.min()), 4),
            }
        )

    df_resumen = pd.DataFrame(resumen)
    print(f"\n=== RESUMEN ESTADÍSTICO DE NDCG@10 ({num_semillas} SEMILLAS) ===")
    print(df_resumen.to_string(index=False))
    print(f"\nTiempo total de ejecución: {time.time() - t0:.1f} segundos.")

    ruta_semillas = RESULTADOS_DIR / "ndcg10_30_semillas.csv"
    ruta_resumen = RESULTADOS_DIR / "resumen_estadistico_30_semillas.csv"
    ruta_figura = RESULTADOS_DIR / "fig_boxplot_ndcg10.png"

    df_semillas.to_csv(ruta_semillas, index=False)
    df_resumen.to_csv(ruta_resumen, index=False)
    generar_boxplot(df_semillas, ruta_figura, num_semillas)

    print(f"Resultados por semilla guardados en: {ruta_semillas}")
    print(f"Resumen estadístico guardado en:    {ruta_resumen}")
    print(f"Diagrama de caja guardado en:       {ruta_figura}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Comparación multi-semilla Módulo 3.")
    parser.add_argument("--demo", action="store_true", help="Modo demo: 5 semillas en vez de 30.")
    args = parser.parse_args()
    ejecutar_comparacion_30_semillas(demo=args.demo)