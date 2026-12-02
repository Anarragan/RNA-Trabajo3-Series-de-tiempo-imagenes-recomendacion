"""
Fase 2 - Módulo 2: Partición estratificada por grupos (sin fuga de información).

Agrupa imágenes casi idénticas en componentes conexas (si A ~ B y B ~ C,
A, B y C quedan en el mismo grupo) y asigna grupos completos a train/val/test.

Uso:
    python particion_sin_fuga.py --umbral-max 3 --semilla 42
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components


def construir_grupos_conexos(
    n_imagenes: int,
    df_pares: pd.DataFrame,
    umbral_max: int,
) -> np.ndarray:
    """Devuelve un array de longitud n_imagenes con el ID de grupo para cada imagen."""
    if df_pares.empty or umbral_max < 0:
        return np.arange(n_imagenes, dtype=np.int32)

    sub = df_pares[df_pares["distancia_hamming"] <= umbral_max]
    if sub.empty:
        return np.arange(n_imagenes, dtype=np.int32)

    filas = np.concatenate([sub["idx_a"].to_numpy(), sub["idx_b"].to_numpy()])
    cols = np.concatenate([sub["idx_b"].to_numpy(), sub["idx_a"].to_numpy()])
    datos = np.ones(len(filas), dtype=np.int8)

    grafo = csr_matrix((datos, (filas, cols)), shape=(n_imagenes, n_imagenes))
    _, etiquetas_grupo = connected_components(csgraph=grafo, directed=False, return_labels=True)
    return etiquetas_grupo


def asignar_particiones_estratificadas(
    df: pd.DataFrame,
    grupos: np.ndarray,
    ratios: tuple[float, float, float] = (0.70, 0.15, 0.15),
    semilla: int = 42,
) -> pd.Series:
    assert np.isclose(sum(ratios), 1.0), "Las proporciones de train/val/test deben sumar 1.0"
    rng = np.random.default_rng(semilla)

    df_temp = df.copy()
    df_temp["grupo"] = grupos

    clases = sorted(df["clase"].unique())
    idx_clase = {c: i for i, c in enumerate(clases)}
    totales_clase = df["clase"].value_counts().reindex(clases).to_numpy(dtype=np.float64)

    objetivos = {
        part: r * totales_clase
        for part, r in zip(["train", "val", "test"], ratios)
    }
    actuales = {
        part: np.zeros(len(clases), dtype=np.float64)
        for part in ["train", "val", "test"]
    }

    info_grupos = []
    for g_id, g_df in df_temp.groupby("grupo", sort=True):
        vec = np.zeros(len(clases), dtype=np.float64)
        for c, cnt in g_df["clase"].value_counts().items():
            vec[idx_clase[c]] = cnt
        # Damos mayor peso a grupos que contienen clases con menor soporte total
        rareza = np.sum(vec / np.maximum(totales_clase, 1.0))
        info_grupos.append((g_id, vec, len(g_df), float(rareza)))

    orden = rng.permutation(len(info_grupos))
    info_grupos = [info_grupos[i] for i in orden]
    info_grupos.sort(key=lambda item: (item[3], item[2]), reverse=True)

    asignacion_grupo = {}
    for g_id, vec, _, _ in info_grupos:
        mejor_part = None
        mejor_score = -np.inf
        for part in ["train", "val", "test"]:
            # Error cuadrático normalizado respecto al objetivo de cada clase
            err_antes = np.sum(((actuales[part] - objetivos[part]) / np.maximum(objetivos[part], 1.0)) ** 2)
            err_despues = np.sum((((actuales[part] + vec) - objetivos[part]) / np.maximum(objetivos[part], 1.0)) ** 2)
            score = err_antes - err_despues
            if score > mejor_score:
                mejor_score = score
                mejor_part = part

        asignacion_grupo[g_id] = mejor_part
        actuales[mejor_part] += vec

    return df_temp["grupo"].map(asignacion_grupo)


def graficar_particiones(df: pd.DataFrame, ruta_salida: Path) -> None:
    tabla = pd.crosstab(df["clase"], df["particion"])
    orden_cols = [c for c in ["train", "val", "test"] if c in tabla.columns]
    tabla = tabla[orden_cols]

    fig, ax = plt.subplots(figsize=(9, 4.8))
    tabla.plot(kind="bar", ax=ax, edgecolor="black")
    ax.set_title("Distribución de imágenes por clase y partición (sin fuga por grupo)")
    ax.set_xlabel("Clase")
    ax.set_ylabel("Número de imágenes")
    ax.tick_params(axis="x", rotation=20)
    ax.legend(title="Partición")
    fig.tight_layout()
    fig.savefig(ruta_salida, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Fase 2 (Módulo 2): Partición sin fuga de información")
    parser.add_argument("--inventario", type=Path, default=Path("resultados/m2_inventario_imagenes.csv"))
    parser.add_argument("--pares", type=Path, default=Path("resultados/m2_pares_similares.csv"))
    parser.add_argument("--umbral-max", type=int, default=3, help="Distancia de Hamming máxima para unir imágenes en un mismo grupo")
    parser.add_argument("--semilla", type=int, default=42)
    parser.add_argument("--salida", type=Path, default=Path("resultados/m2_particiones.csv"))
    parser.add_argument("--figuras", type=Path, default=Path("figuras/m2_distribucion_particiones.png"))
    args = parser.parse_args()

    df = pd.read_csv(args.inventario)
    df_pares = pd.read_csv(args.pares) if args.pares.exists() else pd.DataFrame()

    if not df_pares.empty and "distancia_hamming" in df_pares.columns:
        print("Distribución de pares por distancia de Hamming (hasta umbral de auditoría):")
        print(df_pares["distancia_hamming"].value_counts().sort_index().to_string())

    grupos = construir_grupos_conexos(len(df), df_pares, args.umbral_max)
    particiones = asignar_particiones_estratificadas(df, grupos, semilla=args.semilla)

    df_out = df[["ruta", "clase", "resolucion", "md5", "dhash"]].copy()
    df_out["grupo_similitud"] = grupos
    df_out["particion"] = particiones

    args.salida.parent.mkdir(parents=True, exist_ok=True)
    df_out.to_csv(args.salida, index=False)

    # Verificación explícita de cero fuga entre particiones
    grupos_por_particion = df_out.groupby("grupo_similitud")["particion"].nunique()
    fugas = int((grupos_por_particion > 1).sum())

    print("\n" + "=" * 65)
    print("VERIFICACIÓN DE PARTICIÓN SIN FUGA")
    print("=" * 65)
    print(f"Umbral de Hamming aplicado: <= {args.umbral_max}")
    print(f"Total de imágenes: {len(df_out):,}")
    print(f"Total de grupos conexos: {df_out['grupo_similitud'].nunique():,}")
    print(f"Grupos partidos entre distintas particiones (debe ser 0): {fugas}")

    print("\nConteo de imágenes por partición:")
    print(df_out["particion"].value_counts().to_string())

    print("\nTabla cruzada clase x partición:")
    print(pd.crosstab(df_out["clase"], df_out["particion"], margins=True).to_string())

    args.figuras.parent.mkdir(parents=True, exist_ok=True)
    graficar_particiones(df_out, args.figuras)
    print(f"\nParticiones guardadas en '{args.salida}' y figura en '{args.figuras}'.")


if __name__ == "__main__":
    main()