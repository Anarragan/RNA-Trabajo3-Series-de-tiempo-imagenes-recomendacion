"""
Análisis descriptivo del Módulo 3 (Recomendación de destinos de viaje).

Cubre los requisitos del PDF:
- Datos: nº usuarios, destinos, interacciones, escala de ratings, densidad
  de la matriz usuario-destino, variables disponibles.
- Análisis descriptivo: distribución de interacciones por usuario y por destino,
  concentración en destinos populares, proporción de usuarios con pocas interacciones.

Salidas:
- resultados/analisis_descriptivo_resumen.csv
- resultados/analisis_descriptivo_variables.csv
- resultados/analisis_descriptivo_pocas_interacciones.csv
- resultados/analisis_descriptivo_top10_destinos.csv
"""

import os
import numpy as np
import pandas as pd

from config import RESULTADOS_DIR
from preparacion_datos import cargar_y_particionar


def analizar_dataset():
    print("\n" + "=" * 65)
    print("ANÁLISIS DESCRIPTIVO DEL MÓDULO 3")
    print("=" * 65)

    datos = cargar_y_particionar()

    users = datos["users"]
    dest = datos["dest"]
    inter = datos["inter"]
    n_users = datos["n_users"]
    n_items = datos["n_items"]

    # ----------------------------------------------------------------
    # 1. RESUMEN GENERAL (Datos)
    # ----------------------------------------------------------------
    n_inter = len(inter)
    densidad = n_inter / (n_users * n_items) if (n_users * n_items) > 0 else 0.0

    rating_min = float(inter["Rating"].min())
    rating_max = float(inter["Rating"].max())
    rating_mean = float(inter["Rating"].mean())
    rating_median = float(inter["Rating"].median())

    print("\n--- 1. RESUMEN GENERAL ---")
    print(f"Usuarios:              {n_users}")
    print(f"Destinos:              {n_items}")
    print(f"Interacciones únicas:  {n_inter}")
    print(f"Densidad de la matriz: {densidad:.6%}")
    print(f"Escala de ratings:     [{rating_min:.1f}, {rating_max:.1f}]")
    print(f"Rating medio:          {rating_mean:.3f}")
    print(f"Rating mediano:        {rating_median:.3f}")

    resumen = pd.DataFrame([{
        "N_Usuarios": n_users,
        "N_Destinos": n_items,
        "N_Interacciones_Unicas": n_inter,
        "Densidad_Matriz_%": round(densidad * 100, 6),
        "Rating_Min": rating_min,
        "Rating_Max": rating_max,
        "Rating_Medio": round(rating_mean, 3),
        "Rating_Mediano": rating_median,
    }])
    ruta_resumen = RESULTADOS_DIR / "analisis_descriptivo_resumen.csv"
    resumen.to_csv(ruta_resumen, index=False, encoding="utf-8-sig")
    print(f"\n[OK] Resumen guardado en: {ruta_resumen}")

    # ----------------------------------------------------------------
    # 2. VARIABLES DISPONIBLES (Datos)
    # ----------------------------------------------------------------
    print("\n--- 2. VARIABLES DISPONIBLES ---")
    variables = []
    for df_nombre, df in [("users", users), ("dest", dest), ("inter", inter)]:
        for col in df.columns:
            variables.append({
                "Tabla": df_nombre,
                "Variable": col,
                "Tipo": str(df[col].dtype),
                "No_Nulos": int(df[col].notna().sum()),
                "N_Unicos": int(df[col].nunique()),
                "Ejemplo": str(df[col].dropna().iloc[0])[:60] if df[col].notna().any() else "",
            })
    df_vars = pd.DataFrame(variables)
    ruta_vars = RESULTADOS_DIR / "analisis_descriptivo_variables.csv"
    df_vars.to_csv(ruta_vars, index=False, encoding="utf-8-sig")
    print(f"[OK] Variables guardadas en: {ruta_vars}")
    print(df_vars.to_string(index=False))

    # ----------------------------------------------------------------
    # 3. DISTRIBUCIÓN POR USUARIO
    # ----------------------------------------------------------------
    conteo_usuarios = inter.groupby("u_idx").size().reindex(range(n_users), fill_value=0)

    print("\n--- 3. DISTRIBUCIÓN DE INTERACCIONES POR USUARIO ---")
    print(f"Media:    {conteo_usuarios.mean():.2f}")
    print(f"Mediana:  {conteo_usuarios.median():.1f}")
    print(f"Máximo:   {conteo_usuarios.max()}")
    print(f"Mínimo:   {conteo_usuarios.min()}")

    umbrales = [1, 2, 3, 5, 10]
    filas_pocas = []
    for u in umbrales:
        n_pocos = int((conteo_usuarios <= u).sum())
        pct = n_pocos / n_users * 100
        filas_pocas.append({
            "Umbral_Interacciones": f"<= {u}",
            "N_Usuarios": n_pocos,
            "Porcentaje_%": round(pct, 2),
        })
        print(f"Usuarios con <= {u:2d} interacciones: {n_pocos:5d} ({pct:5.2f}%)")

    df_pocas = pd.DataFrame(filas_pocas)
    ruta_pocas = RESULTADOS_DIR / "analisis_descriptivo_pocas_interacciones.csv"
    df_pocas.to_csv(ruta_pocas, index=False, encoding="utf-8-sig")
    print(f"[OK] Análisis de pocas interacciones guardado en: {ruta_pocas}")

    # ----------------------------------------------------------------
    # 4. CONCENTRACIÓN EN DESTINOS POPULARES
    # ----------------------------------------------------------------
    conteo_destinos = inter.groupby("i_idx").size().reindex(range(n_items), fill_value=0)
    conteo_ordenado = conteo_destinos.sort_values(ascending=False).values
    total = conteo_ordenado.sum()

    print("\n--- 4. CONCENTRACIÓN EN DESTINOS POPULARES ---")
    for top_n in [5, 10, 20, 50]:
        if top_n <= n_items:
            pct = conteo_ordenado[:top_n].sum() / total * 100 if total > 0 else 0.0
            print(f"Top-{top_n:2d} destinos concentran el {pct:5.2f}% de las interacciones")

    top10_idx = np.argsort(-conteo_destinos.values)[:10]
    top10_rows = []
    for rank, i_idx in enumerate(top10_idx, start=1):
        fila = dest.iloc[int(i_idx)]
        top10_rows.append({
            "Ranking": rank,
            "destino_idx": int(i_idx),
            "DestinationID": int(fila.get("DestinationID", i_idx)),
            "Nombre": str(fila.get("Name", "")),
            "Tipo": str(fila.get("Type", "")),
            "Estado": str(fila.get("State", "")),
            "N_Interacciones": int(conteo_destinos.iloc[int(i_idx)]),
        })
    df_top10 = pd.DataFrame(top10_rows)
    ruta_top10 = RESULTADOS_DIR / "analisis_descriptivo_top10_destinos.csv"
    df_top10.to_csv(ruta_top10, index=False, encoding="utf-8-sig")
    print(f"[OK] Top-10 destinos guardado en: {ruta_top10}")
    print(df_top10[["Ranking", "Nombre", "Tipo", "N_Interacciones"]].to_string(index=False))

    # ----------------------------------------------------------------
    # 5. GINI DE POPULARIDAD DE DESTINOS
    # ----------------------------------------------------------------
    def gini(freqs):
        freqs = np.asarray(freqs, dtype=float)
        if len(freqs) == 0 or np.sum(freqs) == 0:
            return 0.0
        freqs = np.sort(freqs)
        n = len(freqs)
        idx = np.arange(1, n + 1)
        return float(2 * np.sum(idx * freqs) / (n * np.sum(freqs)) - (n + 1) / n)

    gini_pop = gini(conteo_destinos.values)
    print(f"\n--- 5. GINI DE POPULARIDAD DE DESTINOS ---")
    print(f"Índice de Gini (datos observados): {gini_pop:.4f}")

    # ----------------------------------------------------------------
    # 6. NOTA SOBRE REAL/SINTÉTICO
    # ----------------------------------------------------------------
    print("\n--- 6. NOTA SOBRE ORIGEN DE LOS DATOS ---")
    print("Según la documentación de Kaggle (Aman Mehra, 'Travel Recommendation Dataset'),")
    print("el dataset es SINTÉTICO. Implicación: los resultados deben interpretarse como")
    print("prueba de concepto, no como evidencia de desempeño en producción real.")

    print("\n" + "=" * 65)
    print("ANÁLISIS DESCRIPTIVO FINALIZADO")
    print("=" * 65)

    return {
        "resumen": resumen,
        "variables": df_vars,
        "pocas_interacciones": df_pocas,
        "top10_destinos": df_top10,
        "gini_popularidad": gini_pop,
    }


if __name__ == "__main__":
    analizar_dataset()