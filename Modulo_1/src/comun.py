"""Reglas comunes de comparación del Módulo 1. Todos los modelos (referencia y redes)
importan de aquí, para usar los mismos datos, particiones, orígenes y métricas.

- Mismos datos: data/base_demanda.csv. Entradas: pasajeros_modelo (sin vacíos).
  Objetivo de evaluación: pasajeros con faltante = 0.
- Mismas particiones:
    entrenamiento  2021-01-01 .. 2022-12-31
    validación     2023-01-01 .. 2023-06-30  (elegir configuración / hiperparámetros)
    prueba         2023-07-01 .. 2023-12-31  (solo para el reporte final)
  La configuración final se reajusta con entrenamiento + validación antes de la prueba.
- Mismos orígenes: en la prueba se decide cada 30 días y se pronostican t+1..t+30.
- Variables de entrada permitidas: solo las conocidas 30 días antes (VARIABLES_CALENDARIO
  y los rezagos de pasajeros_modelo hasta el día t). restricciones_covid queda en la base
  solo para el análisis descriptivo de H6: ningún modelo (referencia ni red) la usa.
- Selección de rutas: con cobertura medida solo en el entrenamiento (preparar_base.py).
- Presupuesto y complejidad: cada modelo agrega una fila a
  resultados/presupuesto.csv (configuraciones, ajustes, tiempo, parámetros entrenables y
  hardware). El tiempo depende del hardware, por eso se reporta junto a él; el presupuesto
  se compara en configuraciones y ajustes, que no dependen de la máquina.
"""
import os
import platform
from pathlib import Path

import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parents[1]
ENTRADA = BASE / "data" / "base_demanda.csv"
RESULTADOS = BASE / "resultados"

FIN_ENTRENAMIENTO = pd.Timestamp("2022-12-31")
FIN_VALIDACION = pd.Timestamp("2023-06-30")
FIN_PRUEBA = pd.Timestamp("2023-12-31")
HORIZONTE = 30
CUANTIL = 0.90
RUTA = ["origen", "destino"]

# Entradas exógenas permitidas para los modelos (conocidas más de 30 días antes)
VARIABLES_CALENDARIO = ["dia_semana", "festivo", "puente", "puente_salida", "puente_retorno",
                        "receso_escolar", "miercoles_santo", "jueves_santo",
                        "domingo_pascua", "temporada_fin_anio", "navidad", "anio_nuevo"]
# Solo para el análisis descriptivo (no se conoce 30 días antes)
SOLO_DESCRIPTIVO = ["restricciones_covid"]


def leer_base():
    return pd.read_csv(ENTRADA, dtype={"origen": str, "destino": str}, parse_dates=["fecha"])


def origenes(inicio, fin):
    """Días de decisión t, cada 30 días, desde el último día de la partición anterior."""
    return list(pd.date_range(inicio, fin - pd.Timedelta(days=1), freq=f"{HORIZONTE}D"))


ORIGENES_VALIDACION = origenes(FIN_ENTRENAMIENTO, FIN_VALIDACION)
ORIGENES_PRUEBA = origenes(FIN_VALIDACION, FIN_PRUEBA)


BLOQUES_HORIZONTE = {"1-7": (1, 7), "8-14": (8, 14), "15-30": (15, 30)}
_ESCALA_MASE = None


def escala_mase():
    """Escala del MASE por ruta: MAE del ingenuo estacional de 7 días dentro del
    entrenamiento (solo pares de días observados). Fija para todos los modelos."""
    global _ESCALA_MASE
    if _ESCALA_MASE is None:
        b = leer_base()
        b = b[b["fecha"] <= FIN_ENTRENAMIENTO].sort_values(RUTA + ["fecha"])
        y = b["pasajeros"].where(b["faltante"] == 0)
        dif = (y - y.groupby([b[c] for c in RUTA]).shift(7)).abs()
        _ESCALA_MASE = dif.groupby([b[c] for c in RUTA]).mean().rename("escala_mase")
    return _ESCALA_MASE


def bloque_horizonte(h):
    """Días 1-7, 8-14 y 15-30 del horizonte."""
    return pd.cut(h, [0, 7, 14, HORIZONTE], labels=list(BLOQUES_HORIZONTE))


def metricas(pred, por=None):
    """Métricas en días con faltante = 0:
    MAE, RMSE, WAPE; MASE (error absoluto / escala_mase de la ruta, promediado);
    cobertura del cuantil alto (y <= q90) y pérdida cuantílica (pinball) del q90:
    rho_tau(u) = max(tau * u, (tau - 1) * u), u = y - q90, tau = CUANTIL."""
    ev = pred[pred["faltante"] == 0]
    ev = ev.join(escala_mase(), on=RUTA)
    e = ev["pasajeros"] - ev["pronostico"]
    u = ev["pasajeros"] - ev["q90"]
    pinball = np.maximum(CUANTIL * u, (CUANTIL - 1) * u)

    def resumen(i):
        y, err = ev.loc[i, "pasajeros"], e.loc[i]
        return pd.Series({
            "n": len(i), "MAE": err.abs().mean(), "RMSE": np.sqrt((err ** 2).mean()),
            "MASE": (err.abs() / ev.loc[i, "escala_mase"]).mean(),
            "WAPE": err.abs().sum() / y.sum(),
            "cobertura_q90": (y <= ev.loc[i, "q90"]).mean(),
            "pinball_q90": pinball.loc[i].mean(),
        })

    if not por:
        return resumen(ev.index).to_frame().T
    return pd.DataFrame({k: resumen(i) for k, i in ev.groupby(por).groups.items()}).T \
        .rename_axis(por).reset_index()


def hardware():
    """Descripción del hardware en que corre el modelo (GPU si la usa, si no CPU)."""
    try:
        import torch
        if torch.cuda.is_available():
            n = torch.cuda.device_count()
            return f"GPU {torch.cuda.get_device_name(0)}" + (f" x{n}" if n > 1 else "")
    except ImportError:
        pass
    return f"CPU {platform.processor() or platform.machine()} ({os.cpu_count()} núcleos)"


def registrar_presupuesto(modelo, familia, configuraciones, ajustes, segundos,
                          parametros, semillas=1, nota="", hardware_=None):
    """Agrega o reemplaza la fila del modelo en resultados/presupuesto.csv."""
    RESULTADOS.mkdir(parents=True, exist_ok=True)
    archivo = RESULTADOS / "presupuesto.csv"
    fila = pd.DataFrame([{
        "modelo": modelo, "familia": familia, "configuraciones_probadas": configuraciones,
        "ajustes_totales": ajustes, "tiempo_total_s": round(segundos, 1),
        "parametros_entrenables": parametros, "semillas": semillas,
        "hardware": hardware_ or hardware(), "nota": nota,
    }])
    if archivo.exists():
        previo = pd.read_csv(archivo)
        fila = pd.concat([previo[previo["modelo"] != modelo], fila], ignore_index=True)
    fila.to_csv(archivo, index=False)
