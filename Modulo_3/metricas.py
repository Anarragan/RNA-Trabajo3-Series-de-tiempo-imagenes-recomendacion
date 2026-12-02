import math
from typing import Dict, Iterable, Sequence, Set, TypeVar

ItemID = TypeVar("ItemID")
UserID = TypeVar("UserID")


def precision_at_k(recomendados: Sequence[ItemID], relevantes: Set[ItemID], k: int) -> float:
    """Calcula la métrica Precision@K para un usuario individual.

    Fórmula matemática:
    $$\\text{Precision@}K = \\frac{|R_u(K) \\cap T_u|}{K}$$

    Donde:
        - $R_u(K)$: lista ordenada de los primeros $K$ ítems recomendados al usuario $u$.
        - $T_u$: conjunto de ítems verdaderamente relevantes para el usuario $u$ en test.
        - $K$: longitud del corte superior (Top-K).

    Args:
        recomendados: Secuencia ordenada de IDs de ítems recomendados.
        relevantes: Conjunto de IDs de ítems relevantes (ground truth).
        k: Número de recomendaciones a evaluar ($K > 0$).

    Returns:
        Proporción de aciertos dentro del Top-K en el rango $[0.0, 1.0]$.
    """
    if k <= 0:
        raise ValueError("El parámetro k debe ser un entero positivo.")

    top_k = list(recomendados)[:k]
    aciertos = sum(1 for item in top_k if item in relevantes)
    return aciertos / float(k)


def recall_at_k(recomendados: Sequence[ItemID], relevantes: Set[ItemID], k: int) -> float:
    """Calcula la métrica Recall@K para un usuario individual.

    Fórmula matemática:
    $$\\text{Recall@}K = \\frac{|R_u(K) \\cap T_u|}{|T_u|}$$

    Donde:
        - $R_u(K)$: lista ordenada de los primeros $K$ ítems recomendados al usuario $u$.
        - $T_u$: conjunto de ítems verdaderamente relevantes para el usuario $u$ en test.

    Args:
        recomendados: Secuencia ordenada de IDs de ítems recomendados.
        relevantes: Conjunto de IDs de ítems relevantes (ground truth).
        k: Número de recomendaciones a evaluar ($K > 0$).

    Returns:
        Fracción de ítems relevantes recuperados en el Top-K en el rango $[0.0, 1.0]$.
        Retorna $0.0$ si el conjunto de relevantes está vacío.
    """
    if k <= 0:
        raise ValueError("El parámetro k debe ser un entero positivo.")
    if not relevantes:
        return 0.0

    top_k = list(recomendados)[:k]
    aciertos = sum(1 for item in top_k if item in relevantes)
    return aciertos / float(len(relevantes))


def ndcg_at_k(recomendados: Sequence[ItemID], relevantes: Set[ItemID], k: int) -> float:
    """Calcula la Ganancia Acumulada Descontada Normalizada (NDCG@K) binaria.

    Fórmulas matemáticas:
    $$\\text{DCG@}K = \\sum_{i=1}^{K} \\frac{\\mathbb{I}(r_i \\in T_u)}{\\log_2(i + 1)}$$

    $$\\text{IDCG@}K = \\sum_{i=1}^{\\min(K, |T_u|)} \\frac{1}{\\log_2(i + 1)}$$

    $$\\text{NDCG@}K = \\frac{\\text{DCG@}K}{\\text{IDCG@}K}$$

    Donde:
        - $r_i$: ítem recomendado en la posición $i$ ($1 \\le i \\le K$).
        - $\\mathbb{I}(r_i \\in T_u)$: función indicadora ($1$ si el ítem es relevante, $0$ en caso contrario).
        - $\\log_2(i + 1)$: factor de descuento logarítmico por posición.

    Args:
        recomendados: Secuencia ordenada de IDs de ítems recomendados.
        relevantes: Conjunto de IDs de ítems relevantes (ground truth).
        k: Número de recomendaciones a evaluar ($K > 0$).

    Returns:
        Valor normalizado de calidad de ranking en el rango $[0.0, 1.0]$.
        Retorna $0.0$ si el conjunto de relevantes está vacío.
    """
    if k <= 0:
        raise ValueError("El parámetro k debe ser un entero positivo.")
    if not relevantes:
        return 0.0

    top_k = list(recomendados)[:k]
    dcg = sum(
        1.0 / math.log2(pos + 2)
        for pos, item in enumerate(top_k)
        if item in relevantes
    )

    limite_ideal = min(k, len(relevantes))
    idcg = sum(1.0 / math.log2(pos + 2) for pos in range(limite_ideal))

    return dcg / idcg if idcg > 0.0 else 0.0


def cobertura_catalogo(
    recomendaciones_por_usuario: Dict[UserID, Sequence[ItemID]],
    total_items_catalogo: int,
    k: int,
) -> float:
    """Calcula la cobertura del catálogo (Catalog Coverage@K) sobre un conjunto de usuarios.

    Fórmula matemática:
    $$\\text{Cobertura@}K = \\frac{\\left|\\bigcup_{u \\in U_{\\text{eval}}} R_u(K)\\right|}{|I|}$$

    Donde:
        - $U_{\\text{eval}}$: conjunto de usuarios evaluados.
        - $R_u(K)$: lista de los primeros $K$ ítems recomendados al usuario $u$.
        - $|I|$: número total de ítems únicos disponibles en el catálogo.

    Args:
        recomendaciones_por_usuario: Diccionario ``{usuario: secuencia_recomendada}``.
        total_items_catalogo: Cardinalidad total del catálogo $|I|$ ($|I| > 0$).
        k: Número de recomendaciones consideradas por usuario ($K > 0$).

    Returns:
        Proporción del catálogo único expuesto en las recomendaciones en $[0.0, 1.0]$.
    """
    if k <= 0:
        raise ValueError("El parámetro k debe ser un entero positivo.")
    if total_items_catalogo <= 0:
        raise ValueError("El total de ítems del catálogo debe ser mayor que cero.")

    items_unicos_recomendados: Set[ItemID] = set()
    for recs in recomendaciones_por_usuario.values():
        items_unicos_recomendados.update(list(recs)[:k])

    return len(items_unicos_recomendados) / float(total_items_catalogo)


def evaluar_ranking_global(
    recomendaciones_por_usuario: Dict[UserID, Sequence[ItemID]],
    relevantes_por_usuario: Dict[UserID, Set[ItemID]],
    total_items_catalogo: int,
    k: int = 10,
) -> Dict[str, float]:
    """Agrega Precision@K, Recall@K, NDCG@K promedio y Cobertura@K sobre todos los usuarios.

    Fórmula de agregación macro:
    $$\\overline{M}@K = \\frac{1}{|U_{\\text{eval}}|} \\sum_{u \\in U_{\\text{eval}}} M_u@K$$

    Args:
        recomendaciones_por_usuario: Diccionario ``{usuario: lista_recomendada}``.
        relevantes_por_usuario: Diccionario ``{usuario: conjunto_relevantes}``.
        total_items_catalogo: Total de ítems disponibles en el catálogo $|I|$.
        k: Corte Top-K de evaluación (por defecto $10$).

    Returns:
        Diccionario con las métricas agregadas redondeadas a 4 decimales.
    """
    usuarios_eval = [u for u, rels in relevantes_por_usuario.items() if len(rels) > 0]
    if not usuarios_eval:
        return {
            "K": float(k),
            "Precision@K": 0.0,
            "Recall@K": 0.0,
            "NDCG@K": 0.0,
            "Cobertura_Catalogo": 0.0,
        }

    n_eval = float(len(usuarios_eval))
    sum_prec = sum(
        precision_at_k(recomendaciones_por_usuario.get(u, ()), relevantes_por_usuario[u], k)
        for u in usuarios_eval
    )
    sum_rec = sum(
        recall_at_k(recomendaciones_por_usuario.get(u, ()), relevantes_por_usuario[u], k)
        for u in usuarios_eval
    )
    sum_ndcg = sum(
        ndcg_at_k(recomendaciones_por_usuario.get(u, ()), relevantes_por_usuario[u], k)
        for u in usuarios_eval
    )

    recs_filtradas = {u: recomendaciones_por_usuario.get(u, ()) for u in usuarios_eval}
    cov = cobertura_catalogo(recs_filtradas, total_items_catalogo, k)

    return {
        "K": int(k),
        "Precision@K": round(sum_prec / n_eval, 4),
        "Recall@K": round(sum_rec / n_eval, 4),
        "NDCG@K": round(sum_ndcg / n_eval, 4),
        "Cobertura_Catalogo": round(cov, 4),
    }


if __name__ == "__main__":
    # Prueba unitaria rápida de verificación (funciones puras)
    recs_ejemplo = [10, 25, 3, 42, 8]
    rels_ejemplo = {25, 8, 99}

    print("=== VERIFICACIÓN UNITARIA DE METRICAS.PY ===")
    print(f"Precision@5: {precision_at_k(recs_ejemplo, rels_ejemplo, k=5):.4f}")  # 2/5 = 0.4000
    print(f"Recall@5:    {recall_at_k(recs_ejemplo, rels_ejemplo, k=5):.4f}")     # 2/3 = 0.6667
    print(f"NDCG@5:      {ndcg_at_k(recs_ejemplo, rels_ejemplo, k=5):.4f}")
    cov = cobertura_catalogo({"u1": recs_ejemplo, "u2": [10, 50, 60, 70, 80]}, total_items_catalogo=100, k=5)
    print(f"Cobertura@5: {cov:.4f}")                                              # 9/100 = 0.0900