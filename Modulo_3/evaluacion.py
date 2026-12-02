import numpy as np
import pandas as pd

from config import RESULTADOS_DIR
from preparacion_datos import cargar_y_particionar
from preprocesamiento import preprocesar_features
from recomendacion_popularidad import calcular_popularidad_train
from metricas import evaluar_ranking_global


def simular_cold_start_popularidad(ranking_pop: np.ndarray, test_user_items: dict, k: int = 10) -> dict:
    """Estrategia 1 (Baseline Cold-Start): Recomienda los Top-K destinos más populares
    en entrenamiento sin usar historial previo del usuario (filtrar_vistos=False).
    """
    top_k_global = ranking_pop[:k].tolist()
    return {u_idx: top_k_global for u_idx in test_user_items.keys()}


def construir_scores_hibrido_contenido(
    prep: dict,
    train_df: pd.DataFrame,
    n_items: int,
    peso_contenido: float = 0.70,
    peso_popularidad: float = 0.30,
) -> np.ndarray:
    """Calcula una matriz de afinidad híbrida (Preferencias declaradas + Popularidad normalizada)
    diseñada específicamente para usuarios nuevos sin historial de interacciones.

    Score(u, i) = w_cont * Match(Preferencias_u, Tipo_i) + w_pop * PopNorm_train(i)
    """
    # Las primeras 5 columnas de user_features e item_features corresponden en orden
    # alfabético a las categorías de preferencias/tipos:
    # ['Adventure', 'Beaches', 'City', 'Historical', 'Nature']
    n_prefs = 5
    u_prefs_mat = prep["user_features"][:, :n_prefs]   # (n_users, 5)
    i_types_mat = prep["item_features"][:, :n_prefs]   # (n_items, 5)

    # 1.0 si el tipo del destino coincide con alguna preferencia declarada del usuario
    matriz_contenido = (u_prefs_mat @ i_types_mat.T > 0).astype(np.float32)

    # Señal de popularidad empírica calculada estrictamente sobre train_df
    pop_counts = np.zeros(n_items, dtype=np.float32)
    for i_idx in train_df["i_idx"]:
        pop_counts[i_idx] += 1.0
    pop_norm = pop_counts / (pop_counts.max() + 1e-8)

    # Combinación lineal híbrida
    scores_hibridos = peso_contenido * matriz_contenido + peso_popularidad * pop_norm[np.newaxis, :]
    return scores_hibridos


def simular_cold_start_hibrido(scores_hibridos: np.ndarray, test_user_items: dict, k: int = 10) -> dict:
    """Estrategia 2 (Híbrido Cold-Start): Genera recomendaciones Top-K para usuarios nuevos
    combinando sus preferencias explícitas declaradas en el registro y la popularidad base.
    """
    recomendaciones = {}
    for u_idx in test_user_items.keys():
        ranking_u = np.argsort(scores_hibridos[u_idx])[::-1][:k]
        recomendaciones[u_idx] = ranking_u.tolist()
    return recomendaciones


def ejecutar_experimento_cold_start(k: int = 10) -> pd.DataFrame:
    """Ejecuta la simulación completa de Cold-Start y cuantifica ambas estrategias en test."""
    datos = cargar_y_particionar()
    prep = preprocesar_features(datos)

    train_df = datos["train_df"]
    n_items = datos["n_items"]
    test_user_items = prep["test_user_items"]

    # Estrategia 1: Top-K Popularidad pura (sin historial del usuario)
    ranking_pop = calcular_popularidad_train(train_df, n_items)
    recs_pop_cold = simular_cold_start_popularidad(ranking_pop, test_user_items, k=k)
    metricas_pop = evaluar_ranking_global(recs_pop_cold, test_user_items, n_items, k=k)
    metricas_pop["Estrategia"] = "1. Top-K Popularidad (Cold-Start)"

    # Estrategia 2: Modelo Híbrido con preferencias declaradas + popularidad
    scores_hibridos = construir_scores_hibrido_contenido(
        prep, train_df, n_items, peso_contenido=0.70, peso_popularidad=0.30
    )
    recs_hib_cold = simular_cold_start_hibrido(scores_hibridos, test_user_items, k=k)
    metricas_hib = evaluar_ranking_global(recs_hib_cold, test_user_items, n_items, k=k)
    metricas_hib["Estrategia"] = "2. Híbrido Preferencias + Popularidad (Cold-Start)"

    df_comparacion = pd.DataFrame([metricas_pop, metricas_hib])[
        ["Estrategia", "K", "Precision@K", "Recall@K", "NDCG@K", "Cobertura_Catalogo"]
    ]

    print(f"\n=== SIMULACIÓN DE USUARIOS NUEVOS (COLD-START) EN TEST (N={len(test_user_items)} usuarios, K={k}) ===")
    print(df_comparacion.to_string(index=False))

    ndcg_base = metricas_pop["NDCG@K"]
    ndcg_hib = metricas_hib["NDCG@K"]
    mejora_ndcg = ((ndcg_hib - ndcg_base) / ndcg_base * 100.0) if ndcg_base > 0 else 0.0
    print(f"\nGanancia relativa de NDCG@{k} del modelo híbrido frente a popularidad: +{mejora_ndcg:.1f}%")

    salida_csv = RESULTADOS_DIR / f"simulacion_cold_start_k{k}.csv"
    df_comparacion.to_csv(salida_csv, index=False)
    print(f"Resultados guardados en: {salida_csv}")
    return df_comparacion


if __name__ == "__main__":
    ejecutar_experimento_cold_start(k=10)