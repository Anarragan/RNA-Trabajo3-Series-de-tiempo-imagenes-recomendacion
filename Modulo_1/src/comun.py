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
  resultados/presupuesto.csv (configuraciones, ajustes, tiempo, parámetros entrenables).
"""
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


def metricas(pred, por=None):
    """MAE, RMSE, WAPE y cobertura del cuantil alto, solo en días con faltante = 0."""
    ev = pred[pred["faltante"] == 0]
    e = ev["pasajeros"] - ev["pronostico"]

    def resumen(i):
        y, err = ev.loc[i, "pasajeros"], e.loc[i]
        return pd.Series({
            "n": len(i), "MAE": err.abs().mean(), "RMSE": np.sqrt((err ** 2).mean()),
            "WAPE": err.abs().sum() / y.sum(),
            "cobertura_q90": (y <= ev.loc[i, "q90"]).mean(),
        })

    if not por:
        return resumen(ev.index).to_frame().T
    return pd.DataFrame({k: resumen(i) for k, i in ev.groupby(por).groups.items()}).T \
        .rename_axis(por).reset_index()


def registrar_presupuesto(modelo, familia, configuraciones, ajustes, segundos,
                          parametros, semillas=1, nota=""):
    """Agrega o reemplaza la fila del modelo en resultados/presupuesto.csv."""
    RESULTADOS.mkdir(parents=True, exist_ok=True)
    archivo = RESULTADOS / "presupuesto.csv"
    fila = pd.DataFrame([{
        "modelo": modelo, "familia": familia, "configuraciones_probadas": configuraciones,
        "ajustes_totales": ajustes, "tiempo_total_s": round(segundos, 1),
        "parametros_entrenables": parametros, "semillas": semillas, "nota": nota,
    }])
    if archivo.exists():
        previo = pd.read_csv(archivo)
        fila = pd.concat([previo[previo["modelo"] != modelo], fila], ignore_index=True)
    fila.to_csv(archivo, index=False)
