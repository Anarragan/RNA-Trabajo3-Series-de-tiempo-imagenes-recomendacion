import os
import argparse
import numpy as np
import pandas as pd
import torch
from sklearn.cluster import KMeans

from config import (
    MODELOS_DIR,
    RESULTADOS_DIR,
    SEED,
    TOP_K,
    NUM_CLUSTERS,
    CTR_ESTIMADO,
    CVR_ESTIMADO,
    PROPORCION_AUDIENCIA,
)
from preparacion_datos import cargar_y_particionar
from preprocesamiento import preprocesar_features

NOMBRE_MODELO = "modelo_twotower_bpr.pt"


def preparar_directorios():
    os.makedirs(str(MODELOS_DIR), exist_ok=True)
    os.makedirs(str(RESULTADOS_DIR), exist_ok=True)


def ruta_modelo():
    return os.path.join(str(MODELOS_DIR), NOMBRE_MODELO)


def calcular_indice_gini(frecuencias):
    frecuencias = np.asarray(frecuencias, dtype=float)
    if len(frecuencias) == 0 or np.sum(frecuencias) == 0:
        return 0.0
    frecuencias = np.sort(frecuencias)
    n = len(frecuencias)
    indices = np.arange(1, n + 1)
    gini = 2 * np.sum(indices * frecuencias) / (n * np.sum(frecuencias)) - (n + 1) / n
    return float(gini)


def obtener_scores(datos, prep):
    print("\n" + "=" * 60)
    print("CARGA DE PUNTUACIONES TWO-TOWER BPR")
    print("=" * 60)

    archivo = ruta_modelo()
    if not os.path.exists(archivo):
        raise FileNotFoundError(
            f"\nNo se encontró el modelo entrenado en: {archivo}\n"
            "Primero ejecuta: python main.py --pasos modelos"
        )

    checkpoint = torch.load(archivo, map_location="cpu", weights_only=False)
    if not isinstance(checkpoint, dict) or "all_scores" not in checkpoint:
        raise ValueError("El archivo del modelo no contiene un checkpoint válido con 'all_scores'.")

    scores = checkpoint["all_scores"]
    if isinstance(scores, torch.Tensor):
        scores = scores.detach().cpu().numpy()
    scores = np.asarray(scores, dtype=float)

    dimensiones_esperadas = (datos["n_users"], datos["n_items"])
    if scores.shape != dimensiones_esperadas:
        raise ValueError(f"Dimensiones inválidas: esperadas {dimensiones_esperadas}, obtenidas {scores.shape}")
    if not np.all(np.isfinite(scores)):
        raise ValueError("La matriz de puntuaciones contiene valores no finitos (NaN o infinito).")

    print(f"Matriz cargada correctamente. Dimensiones: {scores.shape}")
    return scores


def generar_recomendaciones(datos, prep, scores, k=TOP_K):
    print("\n" + "=" * 60)
    print("GENERACIÓN DE RECOMENDACIONES")
    print("=" * 60)

    train_user_items = prep["train_user_items"]
    recomendaciones = {}
    n_users = datos["n_users"]
    n_items = datos["n_items"]

    for usuario in range(n_users):
        puntuaciones = scores[usuario].copy()
        vistos = train_user_items.get(usuario, set())
        if vistos:
            indices_vistos = [int(item) for item in vistos if 0 <= int(item) < n_items]
            puntuaciones[indices_vistos] = -np.inf

        candidatos = np.where(np.isfinite(puntuaciones))[0]
        if len(candidatos) == 0:
            recomendaciones[usuario] = []
            continue

        orden = candidatos[np.argsort(puntuaciones[candidatos])[::-1]]
        recomendaciones[usuario] = [int(item) for item in orden[:k]]

    total = sum(len(lista) for lista in recomendaciones.values())
    print(f"Usuarios procesados: {len(recomendaciones)} | Total de recomendaciones: {total}")
    return recomendaciones


def analizar_concentracion(recomendaciones, n_items):
    frecuencias = np.zeros(n_items, dtype=int)
    for lista in recomendaciones.values():
        for destino in lista:
            destino = int(destino)
            if 0 <= destino < n_items:
                frecuencias[destino] += 1

    total = int(np.sum(frecuencias))
    gini = calcular_indice_gini(frecuencias)
    destinos_recomendados = int(np.sum(frecuencias > 0))
    cobertura = destinos_recomendados / n_items if n_items > 0 else 0.0

    frecuencias_ordenadas = np.sort(frecuencias)[::-1]
    top10 = np.sum(frecuencias_ordenadas[:10]) / total if total > 0 else 0.0
    top50 = np.sum(frecuencias_ordenadas[:50]) / total if total > 0 else 0.0

    resultados = {
        "Gini": gini,
        "Cobertura": cobertura,
        "Concentracion_Top10": top10,
        "Concentracion_Top50": top50,
        "Frecuencias": frecuencias,
        "Total_Recomendaciones": total,
        "Destinos_Recomendados": destinos_recomendados,
    }

    print("\n" + "=" * 60)
    print("RESULTADOS DE CONCENTRACIÓN")
    print("=" * 60)
    print(f"Total de recomendaciones: {total}")
    print(f"Índice de Gini: {gini:.4f}")
    print(f"Cobertura del catálogo: {cobertura:.2%}")
    print(f"Concentración Top-10: {top10:.2%}")
    print(f"Concentración Top-50: {top50:.2%}")
    print(f"Destinos recomendados: {destinos_recomendados}")
    return resultados


def obtener_usuarios_que_conocen(datos, destino_idx):
    interacciones = datos["inter"]
    return set(interacciones.loc[interacciones["i_idx"] == destino_idx, "u_idx"].astype(int).tolist())


def obtener_informacion_destino(dest, destino_idx):
    destino_idx = int(destino_idx)
    if destino_idx < 0 or destino_idx >= len(dest):
        return {"DestinationID": destino_idx, "Destino": f"Destino {destino_idx}", "Tipo": "No disponible", "Estado": "No disponible"}
    fila = dest.iloc[destino_idx]
    return {
        "DestinationID": fila.get("DestinationID", destino_idx),
        "Destino": str(fila.get("Name", f"Destino {destino_idx}")),
        "Tipo": str(fila.get("Type", "No disponible")),
        "Estado": str(fila.get("State", "No disponible")),
    }


def seleccionar_campana(
    datos,
    prep,
    recomendaciones,
    scores,
    n_clusters=NUM_CLUSTERS,
    ctr=CTR_ESTIMADO,
    cvr=CVR_ESTIMADO,
    proporcion_audiencia=PROPORCION_AUDIENCIA,
):
    print("\n" + "=" * 60)
    print("SEGMENTACIÓN Y SIMULACIÓN DE CAMPAÑAS")
    print("=" * 60)

    user_features = prep["user_features"]
    X = user_features.to_numpy(dtype=float) if isinstance(user_features, pd.DataFrame) else np.asarray(user_features, dtype=float)
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)

    n_clusters_real = min(n_clusters, len(X))
    if n_clusters_real < 1:
        raise ValueError("No hay usuarios suficientes para generar clústeres.")

    kmeans = KMeans(n_clusters=n_clusters_real, random_state=SEED, n_init=10)
    etiquetas = kmeans.fit_predict(X)
    print(f"Clústeres generados: {n_clusters_real}")

    resultados_campana = []
    dest = datos["dest"]

    for cluster in range(n_clusters_real):
        usuarios_cluster = np.where(etiquetas == cluster)[0]
        if len(usuarios_cluster) == 0:
            continue

        frecuencia_cluster = {}
        for usuario in usuarios_cluster:
            for destino in recomendaciones.get(int(usuario), []):
                frecuencia_cluster[destino] = frecuencia_cluster.get(destino, 0) + 1

        if not frecuencia_cluster:
            continue

        destino_top = max(frecuencia_cluster, key=frecuencia_cluster.get)
        numero_recomendaciones = frecuencia_cluster[destino_top]

        usuarios_que_conocen = obtener_usuarios_que_conocen(datos, destino_top)
        usuarios_elegibles = [int(u) for u in usuarios_cluster if int(u) not in usuarios_que_conocen]
        total_elegibles = len(usuarios_elegibles)

        if total_elegibles > 0:
            puntuaciones = [(u, float(scores[u, destino_top])) for u in usuarios_elegibles]
            puntuaciones.sort(key=lambda x: x[1], reverse=True)
            cantidad_impactados = min(int(np.ceil(total_elegibles * proporcion_audiencia)), total_elegibles)
            audiencia = puntuaciones[:cantidad_impactados]
            usuarios_impactados = len(audiencia)
            afinidad_promedio = float(np.mean([p for _, p in audiencia])) if audiencia else 0.0
        else:
            usuarios_impactados = 0
            afinidad_promedio = 0.0

        impresiones = usuarios_impactados
        clics_esperados = impresiones * ctr
        conversiones_esperadas = clics_esperados * cvr
        info_destino = obtener_informacion_destino(dest, destino_top)

        resultados_campana.append({
            "Cluster": int(cluster),
            "Usuarios_Cluster": int(len(usuarios_cluster)),
            "Destino_ID": int(destino_top),
            "DestinationID": info_destino["DestinationID"],
            "Destino": info_destino["Destino"],
            "Tipo": info_destino["Tipo"],
            "Estado": info_destino["Estado"],
            "Recomendaciones_Destino": int(numero_recomendaciones),
            "Usuarios_Elegibles": int(total_elegibles),
            "Usuarios_Impactados": int(usuarios_impactados),
            "Proporcion_Audiencia": float(proporcion_audiencia),
            "Afinidad_Promedio": float(afinidad_promedio),
            "Impresiones_Campana": int(impresiones),
            "CTR": float(ctr),
            "Clics_Esperados": float(clics_esperados),
            "CVR": float(cvr),
            "Conversiones_Esperadas": float(conversiones_esperadas),
        })

        print(
            f"Clúster {cluster} | Destino: {info_destino['Destino']} | Elegibles: {total_elegibles} | "
            f"Impactados: {usuarios_impactados} | Clics: {clics_esperados:.2f} | Conv: {conversiones_esperadas:.3f}"
        )

    return pd.DataFrame(resultados_campana)


def exportar_resultados(datos, resultados_concentracion, df_campana):
    ruta_campana = os.path.join(str(RESULTADOS_DIR), "simulacion_campana_negocio.csv")
    df_campana.to_csv(ruta_campana, index=False, encoding="utf-8-sig")

    df_concentracion = pd.DataFrame({
        "Destino_ID": np.arange(datos["n_items"]),
        "Frecuencia_Recomendacion": resultados_concentracion["Frecuencias"],
    }).sort_values(by="Frecuencia_Recomendacion", ascending=False)
    ruta_concentracion = os.path.join(str(RESULTADOS_DIR), "concentracion_recomendaciones.csv")
    df_concentracion.to_csv(ruta_concentracion, index=False, encoding="utf-8-sig")

    resumen = pd.DataFrame([{
        "Gini": resultados_concentracion["Gini"],
        "Cobertura": resultados_concentracion["Cobertura"],
        "Concentracion_Top10": resultados_concentracion["Concentracion_Top10"],
        "Concentracion_Top50": resultados_concentracion["Concentracion_Top50"],
        "Total_Recomendaciones": resultados_concentracion["Total_Recomendaciones"],
        "Destinos_Recomendados": resultados_concentracion["Destinos_Recomendados"],
    }])
    ruta_resumen = os.path.join(str(RESULTADOS_DIR), "resumen_analisis_negocio.csv")
    resumen.to_csv(ruta_resumen, index=False, encoding="utf-8-sig")


def analizar_concentracion_y_campana(
    k=TOP_K,
    n_clusters=NUM_CLUSTERS,
    ctr=CTR_ESTIMADO,
    cvr=CVR_ESTIMADO,
    proporcion_audiencia=PROPORCION_AUDIENCIA,
):
    print("\n" + "=" * 60)
    print("INICIANDO ANÁLISIS DE NEGOCIO")
    print("=" * 60)

    preparar_directorios()
    datos = cargar_y_particionar()
    prep = preprocesar_features(datos)
    scores = obtener_scores(datos, prep)
    recomendaciones = generar_recomendaciones(datos, prep, scores, k=k)
    resultados_concentracion = analizar_concentracion(recomendaciones, datos["n_items"])

    df_campana = seleccionar_campana(
        datos=datos,
        prep=prep,
        recomendaciones=recomendaciones,
        scores=scores,
        n_clusters=n_clusters,
        ctr=ctr,
        cvr=cvr,
        proporcion_audiencia=proporcion_audiencia,
    )

    exportar_resultados(datos, resultados_concentracion, df_campana)
    return resultados_concentracion, df_campana


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Análisis de concentración y simulación de campaña (Módulo 3).")
    parser.add_argument("--k", type=int, default=TOP_K)
    parser.add_argument("--clusters", type=int, default=NUM_CLUSTERS)
    parser.add_argument("--ctr", type=float, default=CTR_ESTIMADO)
    parser.add_argument("--cvr", type=float, default=CVR_ESTIMADO)
    parser.add_argument("--audiencia", type=float, default=PROPORCION_AUDIENCIA)
    args = parser.parse_args()

    analizar_concentracion_y_campana(
        k=args.k,
        n_clusters=args.clusters,
        ctr=args.ctr,
        cvr=args.cvr,
        proporcion_audiencia=args.audiencia,
    )
