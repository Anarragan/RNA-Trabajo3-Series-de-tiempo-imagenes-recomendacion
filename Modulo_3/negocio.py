
import os
import numpy as np
import pandas as pd
import torch

from sklearn.cluster import KMeans

from config import MODELOS_DIR, RESULTADOS_DIR, SEED
from preparacion_datos import cargar_y_particionar
from preprocesamiento import preprocesar_features


# ============================================================
# CONFIGURACIÓN GENERAL
# ============================================================

K = 10
NUM_CLUSTERS = 5

CTR_ESTIMADO = 0.05
CVR_ESTIMADO = 0.10

PROPORCION_AUDIENCIA = 0.20

NOMBRE_MODELO = "modelo_twotower_bpr.pt"


# ============================================================
# 1. PREPARAR DIRECTORIOS
# ============================================================

def preparar_directorios():

    os.makedirs(str(MODELOS_DIR), exist_ok=True)
    os.makedirs(str(RESULTADOS_DIR), exist_ok=True)


def ruta_modelo():

    return os.path.join(
        str(MODELOS_DIR),
        NOMBRE_MODELO
    )


# ============================================================
# 2. CÁLCULO DEL ÍNDICE DE GINI
# ============================================================

def calcular_indice_gini(frecuencias):

    frecuencias = np.asarray(
        frecuencias,
        dtype=float
    )

    if len(frecuencias) == 0:
        return 0.0

    if np.sum(frecuencias) == 0:
        return 0.0

    frecuencias = np.sort(frecuencias)

    n = len(frecuencias)

    indices = np.arange(1, n + 1)

    gini = (
        2 * np.sum(indices * frecuencias)
        / (n * np.sum(frecuencias))
        - (n + 1) / n
    )

    return float(gini)


# ============================================================
# 3. CARGAR MATRIZ DE PUNTUACIONES DEL MODELO
# ============================================================

def obtener_scores(datos, prep):

    print("\n" + "=" * 60)
    print("CARGA DE PUNTUACIONES TWO-TOWER BPR")
    print("=" * 60)

    archivo = ruta_modelo()

    if not os.path.exists(archivo):

        raise FileNotFoundError(
            "\nNo se encontró el modelo entrenado.\n"
            f"Ruta esperada: {archivo}\n\n"
            "Primero ejecuta:\n"
            "python red_neuronal.py\n"
            "Después ejecuta:\n"
            "python negocio.py"
        )

    print("Modelo encontrado.")
    print("Cargando matriz de puntuaciones...")

    checkpoint = torch.load(
        archivo,
        map_location="cpu",
        weights_only=False
    )

    if not isinstance(checkpoint, dict):

        raise ValueError(
            "El archivo del modelo no contiene un checkpoint válido."
        )

    if "all_scores" not in checkpoint:

        raise KeyError(
            "El checkpoint no contiene 'all_scores'. "
            "Ejecuta nuevamente red_neuronal.py para generar "
            "el archivo compatible."
        )

    scores = checkpoint["all_scores"]

    if isinstance(scores, torch.Tensor):

        scores = scores.detach().cpu().numpy()

    scores = np.asarray(
        scores,
        dtype=float
    )

    dimensiones_esperadas = (
        datos["n_users"],
        datos["n_items"]
    )

    if scores.shape != dimensiones_esperadas:

        raise ValueError(
            "Las dimensiones de la matriz de puntuaciones "
            "no coinciden con los datos.\n"
            f"Esperadas: {dimensiones_esperadas}\n"
            f"Obtenidas: {scores.shape}"
        )

    if not np.all(np.isfinite(scores)):

        raise ValueError(
            "La matriz de puntuaciones contiene valores "
            "no finitos (NaN o infinito)."
        )

    print("Matriz cargada correctamente.")
    print(f"Dimensiones: {scores.shape}")

    return scores


# ============================================================
# 4. GENERAR RECOMENDACIONES
# ============================================================

def generar_recomendaciones(
    datos,
    prep,
    scores,
    k=K
):

    print("\n" + "=" * 60)
    print("GENERACIÓN DE RECOMENDACIONES")
    print("=" * 60)

    train_user_items = prep["train_user_items"]

    recomendaciones = {}

    n_users = datos["n_users"]
    n_items = datos["n_items"]

    for usuario in range(n_users):

        puntuaciones = scores[usuario].copy()

        # Excluir destinos que el usuario ya conoce
        vistos = train_user_items.get(
            usuario,
            set()
        )

        if vistos:

            indices_vistos = [
                int(item)
                for item in vistos
                if 0 <= int(item) < n_items
            ]

            puntuaciones[indices_vistos] = -np.inf

        # Seleccionar los mejores K destinos
        candidatos = np.where(
            np.isfinite(puntuaciones)
        )[0]

        if len(candidatos) == 0:

            recomendaciones[usuario] = []
            continue

        orden = candidatos[
            np.argsort(
                puntuaciones[candidatos]
            )[::-1]
        ]

        top_items = orden[:k]

        recomendaciones[usuario] = [
            int(item)
            for item in top_items
        ]

    total = sum(
        len(lista)
        for lista in recomendaciones.values()
    )

    print(f"Usuarios procesados: {len(recomendaciones)}")
    print(f"Total de recomendaciones: {total}")

    return recomendaciones


# ============================================================
# 5. ANALIZAR CONCENTRACIÓN DE RECOMENDACIONES
# ============================================================

def analizar_concentracion(
    recomendaciones,
    n_items
):

    frecuencias = np.zeros(
        n_items,
        dtype=int
    )

    for lista in recomendaciones.values():

        for destino in lista:

            destino = int(destino)

            if 0 <= destino < n_items:

                frecuencias[destino] += 1

    total = int(
        np.sum(frecuencias)
    )

    gini = calcular_indice_gini(
        frecuencias
    )

    destinos_recomendados = int(
        np.sum(frecuencias > 0)
    )

    cobertura = (
        destinos_recomendados / n_items
        if n_items > 0
        else 0.0
    )

    frecuencias_ordenadas = np.sort(
        frecuencias
    )[::-1]

    top10 = (
        np.sum(frecuencias_ordenadas[:10]) / total
        if total > 0
        else 0.0
    )

    top50 = (
        np.sum(frecuencias_ordenadas[:50]) / total
        if total > 0
        else 0.0
    )

    resultados = {

        "Gini": gini,

        "Cobertura": cobertura,

        "Concentracion_Top10": top10,

        "Concentracion_Top50": top50,

        "Frecuencias": frecuencias,

        "Total_Recomendaciones": total,

        "Destinos_Recomendados": destinos_recomendados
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


# ============================================================
# 6. IDENTIFICAR USUARIOS QUE CONOCEN UN DESTINO
# ============================================================

def obtener_usuarios_que_conocen(
    datos,
    destino_idx
):

    interacciones = datos["inter"]

    usuarios = set(

        interacciones.loc[
            interacciones["i_idx"] == destino_idx,
            "u_idx"
        ].astype(int).tolist()

    )

    return usuarios


# ============================================================
# 7. OBTENER INFORMACIÓN DE UN DESTINO
# ============================================================

def obtener_informacion_destino(
    dest,
    destino_idx
):

    destino_idx = int(destino_idx)

    if destino_idx < 0 or destino_idx >= len(dest):

        return {

            "DestinationID": destino_idx,

            "Destino": f"Destino {destino_idx}",

            "Tipo": "No disponible",

            "Estado": "No disponible"
        }

    fila = dest.iloc[destino_idx]

    return {

        "DestinationID": fila.get(
            "DestinationID",
            destino_idx
        ),

        "Destino": str(
            fila.get(
                "Name",
                f"Destino {destino_idx}"
            )
        ),

        "Tipo": str(
            fila.get(
                "Type",
                "No disponible"
            )
        ),

        "Estado": str(
            fila.get(
                "State",
                "No disponible"
            )
        )
    }


# ============================================================
# 8. SEGMENTACIÓN Y SIMULACIÓN DE CAMPAÑAS
# ============================================================

def seleccionar_campana(
    datos,
    prep,
    recomendaciones,
    scores,
    n_clusters=NUM_CLUSTERS,
    ctr=CTR_ESTIMADO,
    cvr=CVR_ESTIMADO,
    proporcion_audiencia=PROPORCION_AUDIENCIA
):

    print("\n" + "=" * 60)
    print("SEGMENTACIÓN Y SIMULACIÓN DE CAMPAÑAS")
    print("=" * 60)

    user_features = prep["user_features"]

    if isinstance(user_features, pd.DataFrame):

        X = user_features.to_numpy(
            dtype=float
        )

    else:

        X = np.asarray(
            user_features,
            dtype=float
        )

    X = np.nan_to_num(
        X,
        nan=0.0,
        posinf=0.0,
        neginf=0.0
    )

    n_clusters_real = min(
        n_clusters,
        len(X)
    )

    if n_clusters_real < 1:

        raise ValueError(
            "No hay usuarios suficientes para generar clústeres."
        )

    # --------------------------------------------------------
    # Aplicar K-Means
    # --------------------------------------------------------

    kmeans = KMeans(
        n_clusters=n_clusters_real,
        random_state=SEED,
        n_init=10
    )

    etiquetas = kmeans.fit_predict(X)

    print(
        f"Clústeres generados: {n_clusters_real}"
    )

    resultados_campana = []

    dest = datos["dest"]

    # --------------------------------------------------------
    # Analizar cada clúster
    # --------------------------------------------------------

    for cluster in range(n_clusters_real):

        usuarios_cluster = np.where(
            etiquetas == cluster
        )[0]

        if len(usuarios_cluster) == 0:
            continue

        frecuencia_cluster = {}

        for usuario in usuarios_cluster:

            lista = recomendaciones.get(
                int(usuario),
                []
            )

            for destino in lista:

                frecuencia_cluster[destino] = (
                    frecuencia_cluster.get(destino, 0) + 1
                )

        if not frecuencia_cluster:
            continue

        # Destino más recomendado dentro del clúster
        destino_top = max(
            frecuencia_cluster,
            key=frecuencia_cluster.get
        )

        numero_recomendaciones = (
            frecuencia_cluster[destino_top]
        )

        # ----------------------------------------------------
        # Excluir usuarios que ya conocen el destino
        # ----------------------------------------------------

        usuarios_que_conocen = (
            obtener_usuarios_que_conocen(
                datos,
                destino_top
            )
        )

        usuarios_elegibles = [

            int(usuario)

            for usuario in usuarios_cluster

            if int(usuario) not in usuarios_que_conocen

        ]

        total_elegibles = len(
            usuarios_elegibles
        )

        # ----------------------------------------------------
        # Seleccionar audiencia
        # ----------------------------------------------------

        if total_elegibles > 0:

            puntuaciones = [

                (
                    usuario,
                    float(scores[usuario, destino_top])
                )

                for usuario in usuarios_elegibles

            ]

            puntuaciones.sort(
                key=lambda x: x[1],
                reverse=True
            )

            cantidad_impactados = int(
                np.ceil(
                    total_elegibles * proporcion_audiencia
                )
            )

            cantidad_impactados = min(
                cantidad_impactados,
                total_elegibles
            )

            audiencia = puntuaciones[
                :cantidad_impactados
            ]

            usuarios_impactados = len(
                audiencia
            )

            afinidad_promedio = (

                np.mean([
                    puntuacion
                    for _, puntuacion in audiencia
                ])

                if audiencia
                else 0.0

            )

        else:

            usuarios_impactados = 0

            afinidad_promedio = 0.0

        # ----------------------------------------------------
        # Simulación de campaña
        # ----------------------------------------------------

        impresiones = usuarios_impactados

        clics_esperados = (
            impresiones * ctr
        )

        conversiones_esperadas = (
            clics_esperados * cvr
        )

        # ----------------------------------------------------
        # Información del destino
        # ----------------------------------------------------

        info_destino = obtener_informacion_destino(
            dest,
            destino_top
        )

        # ----------------------------------------------------
        # Guardar resultados
        # ----------------------------------------------------

        resultados_campana.append({

            "Cluster": int(cluster),

            "Usuarios_Cluster": int(
                len(usuarios_cluster)
            ),

            "Destino_ID": int(destino_top),

            "DestinationID": info_destino[
                "DestinationID"
            ],

            "Destino": info_destino[
                "Destino"
            ],

            "Tipo": info_destino[
                "Tipo"
            ],

            "Estado": info_destino[
                "Estado"
            ],

            "Recomendaciones_Destino": int(
                numero_recomendaciones
            ),

            "Usuarios_Elegibles": int(
                total_elegibles
            ),

            "Usuarios_Impactados": int(
                usuarios_impactados
            ),

            "Proporcion_Audiencia": float(
                proporcion_audiencia
            ),

            "Afinidad_Promedio": float(
                afinidad_promedio
            ),

            "Impresiones_Campana": int(
                impresiones
            ),

            "CTR": float(ctr),

            "Clics_Esperados": float(
                clics_esperados
            ),

            "CVR": float(cvr),

            "Conversiones_Esperadas": float(
                conversiones_esperadas
            )
        })

        # ----------------------------------------------------
        # Mostrar resultados
        # ----------------------------------------------------

        print(f"\nCLÚSTER {cluster}")
        print("-" * 45)

        print(
            f"Usuarios del clúster: {len(usuarios_cluster)}"
        )

        print(
            f"Destino: {info_destino['Destino']}"
        )

        print(
            f"ID interno: {destino_top}"
        )

        print(
            f"ID original: {info_destino['DestinationID']}"
        )

        print(
            f"Recomendaciones del destino: "
            f"{numero_recomendaciones}"
        )

        print(
            f"Usuarios elegibles: {total_elegibles}"
        )

        print(
            f"Usuarios impactados: {usuarios_impactados}"
        )

        print(
            f"CTR estimado: {ctr:.0%}"
        )

        print(
            f"Clics esperados: {clics_esperados:.2f}"
        )

        print(
            f"CVR estimado: {cvr:.0%}"
        )

        print(
            f"Conversiones esperadas: "
            f"{conversiones_esperadas:.3f}"
        )

    return pd.DataFrame(
        resultados_campana
    )


# ============================================================
# 9. EXPORTAR RESULTADOS
# ============================================================

def exportar_resultados(
    datos,
    resultados_concentracion,
    df_campana
):

    # --------------------------------------------------------
    # Exportar resultados de campaña
    # --------------------------------------------------------

    ruta_campana = os.path.join(
        str(RESULTADOS_DIR),
        "simulacion_campana_negocio.csv"
    )

    df_campana.to_csv(
        ruta_campana,
        index=False,
        encoding="utf-8-sig"
    )

    print("\nArchivo de campaña guardado:")
    print(ruta_campana)

    # --------------------------------------------------------
    # Exportar concentración
    # --------------------------------------------------------

    frecuencias = resultados_concentracion[
        "Frecuencias"
    ]

    df_concentracion = pd.DataFrame({

        "Destino_ID": np.arange(
            datos["n_items"]
        ),

        "Frecuencia_Recomendacion": frecuencias

    })

    df_concentracion = df_concentracion.sort_values(
        by="Frecuencia_Recomendacion",
        ascending=False
    )

    ruta_concentracion = os.path.join(
        str(RESULTADOS_DIR),
        "concentracion_recomendaciones.csv"
    )

    df_concentracion.to_csv(
        ruta_concentracion,
        index=False,
        encoding="utf-8-sig"
    )

    print("\nArchivo de concentración guardado:")
    print(ruta_concentracion)

    # --------------------------------------------------------
    # Exportar resumen general
    # --------------------------------------------------------

    resumen = pd.DataFrame([{

        "Gini": resultados_concentracion["Gini"],

        "Cobertura": resultados_concentracion["Cobertura"],

        "Concentracion_Top10": (
            resultados_concentracion["Concentracion_Top10"]
        ),

        "Concentracion_Top50": (
            resultados_concentracion["Concentracion_Top50"]
        ),

        "Total_Recomendaciones": (
            resultados_concentracion["Total_Recomendaciones"]
        ),

        "Destinos_Recomendados": (
            resultados_concentracion["Destinos_Recomendados"]
        )

    }])

    ruta_resumen = os.path.join(
        str(RESULTADOS_DIR),
        "resumen_analisis_negocio.csv"
    )

    resumen.to_csv(
        ruta_resumen,
        index=False,
        encoding="utf-8-sig"
    )

    print("\nResumen general guardado:")
    print(ruta_resumen)


# ============================================================
# 10. FUNCIÓN PRINCIPAL
# ============================================================

def analizar_concentracion_y_campana():

    print("\n")

    print("=" * 60)
    print("INICIANDO ANÁLISIS DE NEGOCIO")
    print("=" * 60)

    preparar_directorios()

    # --------------------------------------------------------
    # Cargar datos
    # --------------------------------------------------------

    print("\nCargando y particionando los datos...")

    datos = cargar_y_particionar()

    print(
        f"Usuarios: {datos['n_users']}"
    )

    print(
        f"Destinos: {datos['n_items']}"
    )

    # --------------------------------------------------------
    # Preprocesamiento
    # --------------------------------------------------------

    print("\nPreprocesando características...")

    prep = preprocesar_features(
        datos
    )

    print(
        f"Matriz de usuarios: "
        f"{prep['user_features'].shape}"
    )

    print(
        f"Matriz de destinos: "
        f"{prep['item_features'].shape}"
    )

    # --------------------------------------------------------
    # Cargar puntuaciones
    # --------------------------------------------------------

    scores = obtener_scores(
        datos,
        prep
    )

    # --------------------------------------------------------
    # Generar recomendaciones
    # --------------------------------------------------------

    recomendaciones = generar_recomendaciones(
        datos,
        prep,
        scores,
        k=K
    )

    # --------------------------------------------------------
    # Analizar concentración
    # --------------------------------------------------------

    resultados_concentracion = analizar_concentracion(
        recomendaciones,
        datos["n_items"]
    )

    # --------------------------------------------------------
    # Segmentar usuarios y simular campañas
    # --------------------------------------------------------

    df_campana = seleccionar_campana(

        datos=datos,

        prep=prep,

        recomendaciones=recomendaciones,

        scores=scores,

        n_clusters=NUM_CLUSTERS,

        ctr=CTR_ESTIMADO,

        cvr=CVR_ESTIMADO,

        proporcion_audiencia=PROPORCION_AUDIENCIA

    )

    # --------------------------------------------------------
    # Exportar resultados
    # --------------------------------------------------------

    exportar_resultados(
        datos,
        resultados_concentracion,
        df_campana
    )

    # --------------------------------------------------------
    # Resumen final
    # --------------------------------------------------------

    print("\n" + "=" * 60)
    print("RESUMEN FINAL DEL ANÁLISIS")
    print("=" * 60)

    print(
        f"Índice de Gini: "
        f"{resultados_concentracion['Gini']:.4f}"
    )

    print(
        f"Cobertura: "
        f"{resultados_concentracion['Cobertura']:.2%}"
    )

    print(
        f"Concentración Top-10: "
        f"{resultados_concentracion['Concentracion_Top10']:.2%}"
    )

    print(
        f"Concentración Top-50: "
        f"{resultados_concentracion['Concentracion_Top50']:.2%}"
    )

    print("\nCampañas simuladas:")

    if not df_campana.empty:

        columnas = [

            "Cluster",

            "Destino",

            "Usuarios_Elegibles",

            "Usuarios_Impactados",

            "Clics_Esperados",

            "Conversiones_Esperadas"

        ]

        print(
            df_campana[columnas].to_string(
                index=False
            )
        )

    else:

        print("No se generaron campañas.")

    print("\n" + "=" * 60)
    print("ANÁLISIS DE NEGOCIO FINALIZADO")
    print("=" * 60)

    return resultados_concentracion, df_campana


# ============================================================
# 11. EJECUCIÓN
# ============================================================

if __name__ == "__main__":

    resultados_concentracion, df_campana = (
        analizar_concentracion_y_campana()
    )
