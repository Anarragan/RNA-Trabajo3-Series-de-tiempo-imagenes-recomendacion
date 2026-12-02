import numpy as np
import pandas as pd
import joblib
from config import MODELOS_DIR, RESULTADOS_DIR
from preparacion_datos import cargar_y_particionar
from preprocesamiento import preprocesar_features

def calcular_popularidad_train(train_df, n_items):
    """Calcula el conteo de visitas positivas por destino usando solo el set de entrenamiento."""
    return (
        train_df["i_idx"]
        .value_counts()
        .reindex(range(n_items), fill_value=0)
        .values.astype(np.float32)
    )

def recomendar_popularidad(u_idx, item_pop, train_user_items, k=5, filtrar_vistos=True):
    """Recomienda los Top-K destinos más populares a un usuario u_idx."""
    scores = item_pop.copy()
    if filtrar_vistos:
        vistos = list(train_user_items.get(u_idx, set()))
        scores[vistos] = -np.inf
    return np.argsort(scores)[::-1][:k]

def evaluar_popularidad(item_pop, train_user_items, test_user_items, k=5):
    """Calcula Precision@K, Recall@K y NDCG@K promedio sobre los usuarios de prueba."""
    precs, recs, ndcgs = [], [], []

    for u_idx, relevantes in test_user_items.items():
        if not relevantes:
            continue
        preds = recomendar_popularidad(u_idx, item_pop, train_user_items, k=k, filtrar_vistos=True)
        hits = [1 if p in relevantes else 0 for p in preds]

        precs.append(sum(hits) / k)
        recs.append(sum(hits) / len(relevantes))

        dcg = sum(h / np.log2(idx + 2) for idx, h in enumerate(hits))
        idcg = sum(1.0 / np.log2(idx + 2) for idx in range(min(k, len(relevantes))))
        ndcgs.append(dcg / idcg if idcg > 0 else 0.0)

    return {
        "K": k,
        "Precision@K": round(float(np.mean(precs)), 4),
        "Recall@K": round(float(np.mean(recs)), 4),
        "NDCG@K": round(float(np.mean(ndcgs)), 4),
    }

if __name__ == "__main__":
    datos = cargar_y_particionar()
    prep = preprocesar_features(datos)

    item_pop = calcular_popularidad_train(datos["train_df"], datos["n_items"])
    joblib.dump(item_pop, MODELOS_DIR / "popularidad_scores.joblib")

    print("\n=== EVALUACIÓN MODELO DE POPULARIDAD ===")
    resultados = []
    for k in [5, 10]:
        res = evaluar_popularidad(item_pop, prep["train_user_items"], prep["test_user_items"], k=k)
        resultados.append(res)
        print(f"K={k:2d} | Precision@{k}: {res['Precision@K']:.4f} | Recall@{k}: {res['Recall@K']:.4f} | NDCG@{k}: {res['NDCG@K']:.4f}")

    pd.DataFrame(resultados).to_csv(RESULTADOS_DIR / "metricas_popularidad.csv", index=False)