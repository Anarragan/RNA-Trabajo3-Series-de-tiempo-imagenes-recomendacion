"""Preparación de datos para las redes (MLP y GRU): escalado por ruta y ventanas.

Reglas (las de comparación están en src/comun.py):
- Escalado lineal por ruta: z = (y - media) / desviación, con media y desviación
  calculadas solo con los días hasta 'hasta' (fin del entrenamiento en la búsqueda;
  fin de la validación en el reajuste final). Se deshace antes de evaluar, así que las
  métricas están en pasajeros, igual que en los modelos de referencia. Al ser lineal, el
  ingenuo y el SARIMA darían el mismo pronóstico con o sin él.
- Ventanas sin mezclar rutas: cada muestra es (ruta r, origen t) y solo usa la serie de r.
    pasado: L días hasta t de pasajeros_modelo escalado + calendario de esos días
    futuro: calendario de t+1..t+30 (se conoce con anticipación)
    objetivo: pasajeros de t+1..t+30, escalado; se enmascaran faltantes y días fuera de
              la partición
- Mismas fechas objetivo para toda longitud L: los orígenes de entrenamiento empiezan en
  el índice LMAX-1, sin importar la L de cada configuración.
- Entradas exógenas: solo comun.VARIABLES_CALENDARIO (restricciones_covid no entra).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

RAIZ_SRC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ_SRC))
sys.path.insert(0, str(RAIZ_SRC / "conocimiento"))
from comun import HORIZONTE, RUTA, VARIABLES_CALENDARIO, leer_base  # noqa: E402
import variables_exogenas  # noqa: E402

# LMAX: la ventana más larga del espacio de búsqueda (config/modelos.yaml, redes.ventanas).
# Los orígenes empiezan en LMAX-1 para que toda L se evalúe en las mismas fechas objetivo.
LMAX = 28


def calendario(fechas):
    """Matriz (días, C): día de la semana en one-hot (7) + columnas binarias."""
    cal, _ = variables_exogenas.construir()
    cal = cal.set_index("fecha").reindex(fechas)
    binarias = [c for c in VARIABLES_CALENDARIO if c != "dia_semana"]
    dia = np.eye(7)[fechas.dayofweek]
    return np.hstack([dia, cal[binarias].to_numpy(float)]).astype(np.float32)


def cargar():
    base = leer_base().sort_values(RUTA + ["fecha"])
    fechas = pd.DatetimeIndex(sorted(base["fecha"].unique()))
    rutas = list(base[RUTA].drop_duplicates().itertuples(index=False, name=None))
    R, T = len(rutas), len(fechas)
    if len(base) != R * T:
        raise SystemExit("La base no tiene una fila por ruta y día")
    real = base["pasajeros"].to_numpy(float, copy=True).reshape(R, T)
    real[base["faltante"].to_numpy().reshape(R, T) == 1] = np.nan   # no se evalúan
    # se agregan HORIZONTE días al final para pronosticar más allá del último origen
    extra = pd.date_range(fechas[-1] + pd.Timedelta(days=1), periods=HORIZONTE, freq="D")
    relleno = np.full((R, HORIZONTE), np.nan)
    return {
        "rutas": rutas, "fechas": fechas,
        "y": np.hstack([base["pasajeros_modelo"].to_numpy(float).reshape(R, T), relleno]),
        "real": np.hstack([real, relleno]),
        "faltante": np.hstack([base["faltante"].to_numpy().reshape(R, T),
                               np.ones((R, HORIZONTE), int)]),
        "cal": calendario(fechas.append(extra)),
    }


def indice(datos, fecha):
    return int((pd.Timestamp(fecha) - datos["fechas"][0]).days)


def escalador(datos, hasta):
    """Media y desviación por ruta con los días hasta 'hasta' (inclusive)."""
    y = datos["y"][:, :indice(datos, hasta) + 1]
    media, desv = y.mean(axis=1), y.std(axis=1)
    return media, np.where(desv > 0, desv, 1.0)


def origenes_entrenamiento(datos, fin, paso, lmax=LMAX):
    """Orígenes t cuyo horizonte completo queda dentro de la partición (<= fin)."""
    return np.arange(lmax - 1, indice(datos, fin) - HORIZONTE + 1, paso)


def ventanas(datos, origenes, L, esc, fin):
    """Muestras de todas las rutas para los orígenes dados (índices de día)."""
    media, desv = esc
    R = len(datos["rutas"])
    O = np.asarray(origenes)
    z = (datos["y"] - media[:, None]) / desv[:, None]
    zr = (datos["real"] - media[:, None]) / desv[:, None]

    ip = O[:, None] + np.arange(-L + 1, 1)                    # (O, L)
    iff = O[:, None] + np.arange(1, HORIZONTE + 1)            # (O, H)
    cal = datos["cal"]
    pasado = np.concatenate([
        z[:, ip][..., None],                                   # (R, O, L, 1)
        np.broadcast_to(cal[ip], (R,) + cal[ip].shape)], axis=-1)
    futuro = np.broadcast_to(cal[iff].reshape(len(O), -1), (R, len(O), HORIZONTE * cal.shape[1]))
    objetivo = zr[:, iff]
    mascara = ~np.isnan(objetivo) & (iff <= indice(datos, fin))[None]

    n = R * len(O)
    return {
        "pasado": pasado.reshape(n, L, -1).astype(np.float32),
        "futuro": np.ascontiguousarray(futuro.reshape(n, -1), dtype=np.float32),
        "ruta": np.repeat(np.arange(R), len(O)),
        "origen": np.tile(O, R),
        "objetivo": np.nan_to_num(objetivo.reshape(n, HORIZONTE)).astype(np.float32),
        "mascara": mascara.reshape(n, HORIZONTE).astype(np.float32),
    }


def a_tabla(datos, muestras, pred_z, esc, fin):
    """Pronóstico escalado -> tabla en pasajeros con el formato de los modelos de
    referencia (para usar comun.metricas)."""
    media, desv = esc
    r, o = muestras["ruta"], muestras["origen"]
    pred = np.maximum(pred_z * desv[r, None] + media[r, None], 0)
    h = np.arange(1, HORIZONTE + 1)
    idx = o[:, None] + h
    dentro = idx <= indice(datos, fin)
    rutas = np.array(datos["rutas"], dtype=object)
    todas = datos["fechas"].append(pd.date_range(datos["fechas"][-1] + pd.Timedelta(days=1),
                                                 periods=HORIZONTE, freq="D"))
    rr = np.repeat(r, HORIZONTE)[dentro.ravel()]
    ii = idx[dentro]
    tabla = pd.DataFrame({
        "origen": [rutas[x][0] for x in rr], "destino": [rutas[x][1] for x in rr],
        "fecha_origen": todas[np.repeat(o, HORIZONTE)[dentro.ravel()]],
        "fecha": todas[ii], "h": np.tile(h, len(o))[dentro.ravel()],
        "pronostico": pred[dentro],
        "pasajeros": datos["real"][rr, ii],
        "faltante": datos["faltante"][rr, ii],
    })
    tabla["q90"] = tabla["pronostico"]
    return tabla


def subconjunto(datos, n_rutas, hasta):
    """Las n rutas con más pasajeros hasta 'hasta' (modo demo)."""
    total = np.nansum(datos["real"][:, :indice(datos, hasta) + 1], axis=1)
    elegidas = np.sort(np.argsort(-total)[:n_rutas])
    sub = {k: (v[elegidas] if k in ("y", "real", "faltante") else v) for k, v in datos.items()}
    sub["rutas"] = [datos["rutas"][i] for i in elegidas]
    return sub
