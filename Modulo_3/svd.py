import numpy as np
import pandas as pd
import joblib
from sklearn.decomposition import TruncatedSVD
from config import MODELOS_DIR, RESULTADOS_DIR, SEED
from preparacion_datos import cargar_y_particionar
from preprocesamiento import preprocesar_features

# CAMBIO: alineado con main.py y figuras_modulo3.py (antes 16)
SVD_COMPONENTS = 32


def entrenar_svd(train_df, n_users, n_items, n_components=SVD_COMPONENTS):
    """Construye la matriz usuario-destino de entrenamiento y ajusta TruncatedSVD."""
    R_train = np.zeros((n_users, n_items), dtype=np.float32)
    for row in train_df.itertuples():
        R_train[row.u_idx, row.i_idx] = float(row.Rating)

    n_comp = min(n_components, n_items - 1)
    svd = TruncatedSVD(n_components=n_comp, random_state=SEED)
    U = svd.fit_transform(R_train)
    Vt = svd.components_
    scores_matrix = U @ Vt

    var_exp = svd.explained_variance_ratio_.sum()
    print(f"[SVD] Modelo entrenado con {n_comp} componentes (Varianza explicada: {var_exp:.2%}).")
    return svd, scores_matrix


def recomendar_svd(u_idx, scores_matrix, train_user_items, k=10, filtrar_vistos=True):
    """Genera los Top-K destinos recomendados para el usuario u_idx usando SVD."""
    scores = scores_matrix[u_idx].copy()
    if filtrar_vistos:
        vistos = list(train_user_items.get(u_idx, set()))
        scores[vistos] = -np.inf
    return np.argsort(scores)[::-1][:k]


def evaluar_svd(scores_matrix, train_user_items, test_user_items, n_items, k=10):
    """Calcula Precision@K, Recall@K, NDCG@K y Cobertura del catálogo sobre test."""
    precs, recs, ndcgs = [], [], []
    recomendados_unicos = set()

    for u_idx, relevantes in test_user_items.items():
        if not relevantes:
            continue
        preds = recomendar_svd(u_idx, scores_matrix, train_user_items, k=k, filtrar_vistos=True)
        recomendados_unicos.update(preds)

        hits = [1 if p in relevantes else 0 for p in preds]
        precs.append(sum(hits) / k)
        recs.append(sum(hits) / len(relevantes))

        dcg = sum(h / np.log2(idx + 2) for idx, h in enumerate(hits))
        idcg = sum(1.0 / np.log2(idx + 2) for idx in range(min(k, len(relevantes))))
        ndcgs.append(dcg / idcg if idcg > 0 else 0.0)

    cobertura = len(recomendados_unicos) / n_items
    return {
        "K": k,
        "Precision@K": round(float(np.mean(precs)), 4),
        "Recall@K": round(float(np.mean(recs)), 4),
        "NDCG@K": round(float(np.mean(ndcgs)), 4),
        "Cobertura_Catalogo": round(float(cobertura), 4),
    }


if __name__ == "__main__":
    datos = cargar_y_particionar()
    prep = preprocesar_features(datos)

    svd_model, scores_matrix = entrenar_svd(
        datos["train_df"], datos["n_users"], datos["n_items"], n_components=SVD_COMPONENTS
    )
    joblib.dump({"model": svd_model, "scores_matrix": scores_matrix}, MODELOS_DIR / "modelo_svd.joblib")

    print("\n=== EVALUACIÓN FILTRADO COLABORATIVO (SVD) ===")
    resultados = []
    for k in [5, 10]:
        res = evaluar_svd(
            scores_matrix, prep["train_user_items"], prep["test_user_items"], datos["n_items"], k=k
        )
        resultados.append(res)
        print(
            f"K={k:2d} | Precision@{k}: {res['Precision@K']:.4f} | "
            f"Recall@{k}: {res['Recall@K']:.4f} | NDCG@{k}: {res['NDCG@K']:.4f} | "
            f"Cobertura: {res['Cobertura_Catalogo']:.2%}"
        )

    pd.DataFrame(resultados).to_csv(RESULTADOS_DIR / "metricas_svd.csv", index=False)