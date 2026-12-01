"""Modelo de referencia 2: SARIMA(p, d, q)(P, D, Q)_7 por ruta, sin variables exógenas.

El valor de cada día es una combinación lineal de valores y errores pasados de la misma
ruta, con ciclo semanal (s = 7). Se implementa con la clase SARIMAX de statsmodels sin
pasarle exog, que es exactamente un SARIMA.

Comparación justa (src/comun.py):
  - Mismos datos, particiones, orígenes y métricas que las redes.
  - Búsqueda: D = 1 y d = 0 fijos; p en {0,1,2,3}, q en {0,1}, P en {0,1}, Q = 1
    (16 configuraciones por ruta). Se elige por ruta el orden de menor MAE en VALIDACIÓN
    con los mismos orígenes cada 30 días (no por AIC), igual que se elegirán las redes.
  - La configuración elegida se reajusta con entrenamiento + validación y se evalúa en la
    prueba aplicando los parámetros a los datos hasta cada origen (sin ver el futuro).
  - Se reportan configuraciones, ajustes totales, tiempo y parámetros entrenables
    (coeficientes AR, MA, estacionales y la varianza, sumados en las 224 rutas).
  - El ajuste por máxima verosimilitud es determinista: no hay semillas que variar.

q90: límite superior del intervalo de predicción del 80 % (cuantil 90 %).

Salida: resultados/modelos_referencia/sarima_{predicciones,metricas,ordenes}.csv
        fila "sarima" en resultados/presupuesto.csv
"""
import itertools
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from statsmodels.tsa.statespace.sarimax import SARIMAX

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from comun import (CUANTIL, FIN_ENTRENAMIENTO, FIN_PRUEBA, FIN_VALIDACION,  # noqa: E402
                   HORIZONTE, ORIGENES_PRUEBA, ORIGENES_VALIDACION, RESULTADOS, RUTA,
                   leer_base, metricas, registrar_presupuesto)
import configuracion  # noqa: E402

SALIDA = RESULTADOS / "modelos_referencia"


def grilla(conf):
    """Órdenes candidatos (config/modelos.yaml, sección sarima)."""
    c = conf["sarima"]
    return [((p, c["d"], q), (P, c["D"], c["Q"], c["s"]))
            for p, q, P in itertools.product(c["p"], c["q"], c["P"])]


def ajustar(y, orden, estacional):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return SARIMAX(y, order=orden, seasonal_order=estacional,
                       trend="n").fit(disp=False, maxiter=200)


def pronosticar(res, y, g, origenes_, fin):
    filas = []
    for t in origenes_:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            f = res.apply(y[y.index <= t]).get_forecast(HORIZONTE)  # mismos parámetros
        fechas = f.predicted_mean.index
        dentro = fechas <= fin
        fechas = fechas[dentro]
        media = f.predicted_mean.to_numpy()[dentro]
        alto = f.conf_int(alpha=2 * (1 - CUANTIL)).iloc[:, 1].to_numpy()[dentro]
        desv = f.se_mean.to_numpy()[dentro]  # permite cualquier cuantil sin reajustar
        filas.append(pd.DataFrame({
            "fecha_origen": t, "fecha": fechas, "h": (fechas - t).days,
            "pronostico": np.maximum(media, 0), "q90": np.maximum(alto, 0),
            "desv": desv,
            "pasajeros": g["pasajeros"].reindex(fechas).to_numpy(),
            "faltante": g["faltante"].reindex(fechas).to_numpy(),
        }))
    return pd.concat(filas, ignore_index=True)


def predecir_ruta(o, d, g, GRILLA):
    g = g.set_index("fecha").sort_index().asfreq("D")
    y = g["pasajeros_modelo"].astype(float)

    # 1) Búsqueda: ajustar en entrenamiento, puntuar en validación
    mejor, ajustes = None, 0
    for orden, estacional in GRILLA:
        try:
            res = ajustar(y[y.index <= FIN_ENTRENAMIENTO], orden, estacional)
        except Exception:
            continue
        ajustes += 1
        mae = metricas(pronosticar(res, y, g, ORIGENES_VALIDACION, FIN_VALIDACION))["MAE"].iloc[0]
        if np.isfinite(mae) and (mejor is None or mae < mejor[0]):
            mejor = (mae, orden, estacional)
    mae_val, orden, estacional = mejor

    # 2) Reajuste final con entrenamiento + validación y evaluación en prueba
    final = ajustar(y[y.index <= FIN_VALIDACION], orden, estacional)
    ajustes += 1
    pred = pronosticar(final, y, g, ORIGENES_PRUEBA, FIN_PRUEBA)
    pred.insert(0, "destino", d)
    pred.insert(0, "origen", o)
    info = {"origen": o, "destino": d, "p": orden[0], "d": orden[1], "q": orden[2],
            "P": estacional[0], "D": estacional[1], "Q": estacional[2], "s": estacional[3],
            "mae_validacion": mae_val, "parametros": len(final.params), "ajustes": ajustes}
    return pred, info


if __name__ == "__main__":
    a = configuracion.argumentos().parse_args()
    GRILLA = grilla(configuracion.cargar(a.set, a.config))
    inicio = time.perf_counter()
    base = leer_base()
    rutas = list(base.groupby(RUTA))
    print(f"SARIMA: {len(rutas)} rutas x {len(GRILLA)} órdenes...", flush=True)
    salidas = Parallel(n_jobs=-1)(delayed(predecir_ruta)(o, d, g, GRILLA) for (o, d), g in rutas)
    segundos = time.perf_counter() - inicio  # tiempo de reloj con todos los núcleos

    pred = pd.concat([p for p, _ in salidas], ignore_index=True)
    info = pd.DataFrame([r for _, r in salidas])

    SALIDA.mkdir(parents=True, exist_ok=True)
    pred.to_csv(SALIDA / "sarima_predicciones.csv", index=False)
    info.to_csv(SALIDA / "sarima_ordenes.csv", index=False)
    metricas(pred, RUTA).to_csv(SALIDA / "sarima_metricas.csv", index=False)
    registrar_presupuesto(
        "sarima", "referencia", configuraciones=len(GRILLA), ajustes=int(info["ajustes"].sum()),
        segundos=segundos, parametros=int(info["parametros"].sum()), semillas=1,
        nota=f"un modelo por ruta ({len(rutas)}); determinista; tiempo de reloj en paralelo")

    print("\nÓrdenes elegidos (número de rutas):")
    print(info.groupby(["p", "d", "q", "P", "D", "Q"]).size().to_string())
    print("\nPrueba (jul - dic 2023):")
    print(metricas(pred).round(3).to_string(index=False))
    print(f"\nAjustes: {info['ajustes'].sum()} | tiempo: {segundos:.0f} s | "
          f"parámetros entrenables: {info['parametros'].sum()} "
          f"(media {info['parametros'].mean():.1f} por ruta)")
