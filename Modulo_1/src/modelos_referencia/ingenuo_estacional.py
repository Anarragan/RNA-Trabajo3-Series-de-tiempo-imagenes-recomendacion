"""Modelo de referencia 1: ingenuo estacional (mismo día de la semana anterior).

Caso de uso: en el día t (origen) se pronostican los días t+1 ... t+30 de cada ruta solo
con lo observado hasta t. Para un día D del horizonte el pronóstico es el último valor
conocido del mismo día de la semana:
    ŷ(D) = y(D - 7k),  k = ceil((D - t) / 7)
(k = 1 para t+1..t+7, k = 2 para t+8..t+14, ...).

Cuantil alto (q90): ŷ(D) + cuantil 90 % del error de este mismo pronóstico (con el mismo k)
en entrenamiento + validación de la ruta. Se usa en la pregunta de negocio 3.

Comparación justa (src/comun.py): mismos datos, particiones, orígenes y métricas que las
redes. No tiene hiperparámetros ni parámetros entrenables (0) y es determinista, así que
basta 1 configuración y 1 corrida. Se reporta en validación y en prueba.

Salida: resultados/modelos_referencia/ingenuo_{predicciones,metricas}.csv
        fila "ingenuo_estacional" en resultados/presupuesto.csv
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from comun import (CUANTIL, FIN_VALIDACION, HORIZONTE, ORIGENES_PRUEBA,  # noqa: E402
                   ORIGENES_VALIDACION, RESULTADOS, RUTA, leer_base, metricas,
                   registrar_presupuesto)
import configuracion  # noqa: E402

SALIDA = RESULTADOS / "modelos_referencia"


def pronostico(serie, t, fin):
    """Pronóstico de t+1..t+30 (sin pasar de fin) con lo conocido hasta t."""
    fechas = pd.date_range(t + pd.Timedelta(days=1), periods=HORIZONTE, freq="D")
    fechas = fechas[fechas <= fin]
    k = np.ceil((fechas - t).days.to_numpy() / 7).astype(int)
    return fechas, k, serie.reindex(fechas - pd.to_timedelta(7 * k, unit="D")).to_numpy()


def margen_q90(serie, observado, hasta, nivel=CUANTIL):
    """Cuantil 'nivel' del error y - ŷ por cada k, con datos hasta 'hasta'."""
    s, real = serie[serie.index <= hasta], observado[observado.index <= hasta]
    margen = {}
    for k in range(1, int(np.ceil(HORIZONTE / 7)) + 1):
        e = (real - s.shift(7 * k)).dropna().to_numpy()
        margen[k] = np.quantile(e, nivel) if len(e) else 0.0
    return margen


def margenes(base, hasta, niveles):
    """Márgenes para una grilla de cuantiles (preguntas de negocio sin reentrenar)."""
    filas = []
    for (o, d), g in base.groupby(RUTA):
        g = g.set_index("fecha").sort_index()
        obs = g["pasajeros"].where(g["faltante"] == 0)
        for nivel in niveles:
            for k, m in margen_q90(g["pasajeros_modelo"], obs, hasta, nivel).items():
                filas.append((o, d, k, nivel, m))
    return pd.DataFrame(filas, columns=RUTA + ["k", "cuantil", "margen"])


def predecir_ruta(g, origenes_, fin):
    g = g.set_index("fecha").sort_index()
    serie = g["pasajeros_modelo"]
    observado = g["pasajeros"].where(g["faltante"] == 0)
    margen = margen_q90(serie, observado, origenes_[0])  # solo lo conocido antes de evaluar

    filas = []
    for t in origenes_:
        fechas, k, yhat = pronostico(serie, t, fin)
        filas.append(pd.DataFrame({
            "fecha_origen": t, "fecha": fechas, "h": (fechas - t).days,
            "pronostico": yhat,
            "q90": np.maximum(yhat + np.array([margen[x] for x in k]), 0),
            "pasajeros": g["pasajeros"].reindex(fechas).to_numpy(),
            "faltante": g["faltante"].reindex(fechas).to_numpy(),
        }))
    return pd.concat(filas, ignore_index=True)


def predecir(base, origenes_, fin):
    partes = []
    for (o, d), g in base.groupby(RUTA):
        p = predecir_ruta(g, origenes_, fin)
        p.insert(0, "destino", d)
        p.insert(0, "origen", o)
        partes.append(p)
    return pd.concat(partes, ignore_index=True)


if __name__ == "__main__":
    a = configuracion.argumentos().parse_args()
    niveles = configuracion.cuantiles(configuracion.cargar(a.set, a.config))
    inicio = time.perf_counter()
    base = leer_base()
    val = predecir(base, ORIGENES_VALIDACION, FIN_VALIDACION)
    prueba = predecir(base, ORIGENES_PRUEBA, ORIGENES_PRUEBA[-1] + pd.Timedelta(days=HORIZONTE))
    prueba = prueba[prueba["fecha"] <= pd.Timestamp("2023-12-31")]
    segundos = time.perf_counter() - inicio

    SALIDA.mkdir(parents=True, exist_ok=True)
    prueba.to_csv(SALIDA / "ingenuo_predicciones.csv", index=False)
    metricas(prueba, RUTA).to_csv(SALIDA / "ingenuo_metricas.csv", index=False)
    margenes(base, ORIGENES_PRUEBA[0], niveles).to_csv(SALIDA / "ingenuo_margenes.csv",
                                                       index=False)
    registrar_presupuesto("ingenuo_estacional", "referencia", configuraciones=1, ajustes=0,
                          segundos=segundos, parametros=0, semillas=1,
                          nota="determinista, sin parámetros")

    print("Validación (ene - jun 2023):")
    print(metricas(val).round(3).to_string(index=False))
    print("\nPrueba (jul - dic 2023):")
    print(metricas(prueba).round(3).to_string(index=False))
    print(f"\nTiempo: {segundos:.1f} s | parámetros entrenables: 0 | Guardado en {SALIDA}")
