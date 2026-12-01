"""Recalibración del cuantil alto por tipo de día (sin reentrenar ningún modelo).

Problema. El margen del cuantil alto de cada modelo (pronóstico + cuantil del error en
validación, por ruta y semana del horizonte) se calibró en ene-jun 2023, un periodo con
pocos días de temporada. En la prueba la cobertura del q90 queda en 0,86-0,88: es correcta
en días normales (0,90-0,93) y se cae en festivos y puentes (0,76-0,83) y en el fin de año
(0,61-0,79). El margen es "promedio" y no distingue el tipo de día.

Método (conformal estratificado por tipo de día, multiplicativo):
  1. Tipo de día, conocido con años de anticipación (calendario, sin pasajeros):
       dia_bajo        25 de diciembre y 1 de enero (la demanda cae)
       fin_anio        resto de la temporada 15 dic - 15 ene
       festivo_puente  festivos, puentes (salida y retorno), Semana Santa, recesos escolares
       normal          los demás
  2. Errores normalizados de la historia: z = (y - ŷ_ingenuo,k) / escala_r, con el ingenuo
     estacional a k = 1..5 semanas (el mismo horizonte de 30 días) y escala_r la del MASE.
     Solo días observados y hasta la fecha 'hasta' (para la prueba: 2023-06-30, todo
     conocido antes del primer día de decisión; para el pronóstico de 2024: 2023-12-31).
  3. Factor de ensanchamiento por tipo y nivel tau (> 0,5), anclado en los días normales:
       rho_tau(tipo) = [Q_tau(z | tipo) - Q_0.5(z | tipo)] / [Q_tau(z | normal) - Q_0.5(z | normal)]
     Mide cuánto más ancha es la cola superior del error en ese tipo de día que en un día
     normal. Es independiente del nivel de cada ruta (z está normalizado) y del sesgo de
     ubicación del ingenuo (se resta la mediana), así que se puede aplicar a modelos que sí
     conocen el calendario (las redes).
  4. Margen recalibrado = margen original x rho_tau(tipo del día), si el margen es positivo.
     En días normales rho = 1: el margen no cambia.

Por qué multiplicativo y no aditivo: el desplazamiento aditivo trasladaría a las redes el
sesgo del ingenuo en festivos (que no conoce el calendario). El método se fijó por ese
argumento, antes de mirar la prueba; resultados/evaluacion/recalibracion_comparacion.csv
muestra también la variante aditiva como análisis de sensibilidad.

Por qué no se reentrena con pérdida cuantílica: sería lo ideal (la red aprendería el
cuantil condicionado al calendario), pero cuesta horas de GPU; queda como trabajo futuro.
"""
from functools import lru_cache

import numpy as np
import pandas as pd

from comun import FIN_VALIDACION, RUTA, escala_mase, leer_base

TIPOS = ["normal", "festivo_puente", "fin_anio", "dia_bajo"]
_ALTA = ["festivo", "puente", "puente_salida", "puente_retorno", "receso_escolar",
         "miercoles_santo", "jueves_santo", "domingo_pascua"]
SEMANAS = 5          # k = 1..5 cubre el horizonte de 30 días


def tipo_dia(df):
    bajo = (df["navidad"] == 1) | (df["anio_nuevo"] == 1)
    fin = (df["temporada_fin_anio"] == 1) & ~bajo
    alta = df[_ALTA].sum(axis=1) > 0
    return np.select([bajo, fin, alta], ["dia_bajo", "fin_anio", "festivo_puente"], "normal")


@lru_cache(maxsize=1)
def _base():
    return leer_base().sort_values(RUTA + ["fecha"]).reset_index(drop=True)


@lru_cache(maxsize=1)
def calendario():
    """fecha -> tipo de día, 2021-2024 (incluye el horizonte del pronóstico final, después
    de la base). Sale de conocimiento/variables_exogenas.py, el mismo calendario de la base."""
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parent / "conocimiento"))
    import variables_exogenas
    c = variables_exogenas.construir()[0].set_index("fecha")
    return pd.Series(tipo_dia(c), index=c.index, name="tipo")


def errores_historicos(hasta):
    """z = (y - ingenuo a k semanas) / escala de la ruta, días observados hasta 'hasta'."""
    b = _base()
    y = b["pasajeros"].where(b["faltante"] == 0)
    g = b.groupby(RUTA)["pasajeros_modelo"]
    esc = b.join(escala_mase(), on=RUTA)["escala_mase"]
    tipo = tipo_dia(b)
    partes = []
    for k in range(1, SEMANAS + 1):
        z = (y - g.shift(7 * k)) / esc
        partes.append(pd.DataFrame({"fecha": b["fecha"], "tipo": tipo, "k": k, "z": z}))
    h = pd.concat(partes, ignore_index=True)
    return h[(h["fecha"] <= hasta) & h["z"].notna() & np.isfinite(h["z"])]


@lru_cache(maxsize=4)
def factores(hasta=FIN_VALIDACION, niveles=tuple(np.round(np.arange(0.50, 1.00, 0.01), 2))):
    """Tabla tipo x cuantil con el factor rho y el desplazamiento aditivo (sensibilidad)."""
    h = errores_historicos(pd.Timestamp(hasta))
    z = {t: h.loc[h["tipo"] == t, "z"].to_numpy() for t in TIPOS}
    filas = []
    for tau in niveles:
        q = {t: (np.quantile(z[t], tau), np.quantile(z[t], 0.5)) for t in TIPOS}
        ancho_normal = q["normal"][0] - q["normal"][1]
        for t in TIPOS:
            rho = 1.0 if tau <= 0.5 or ancho_normal <= 0 else (q[t][0] - q[t][1]) / ancho_normal
            filas.append({"tipo": t, "cuantil": round(float(tau), 2), "factor": max(rho, 0.0),
                          "desplazamiento": q[t][0] - q["normal"][0], "n": len(z[t])})
    return pd.DataFrame(filas)


def factor_por_fecha(fechas, nivel, hasta=FIN_VALIDACION):
    """rho del nivel para cada fecha (array alineado con 'fechas')."""
    f = factores(pd.Timestamp(hasta))
    f = f[np.isclose(f["cuantil"], round(float(nivel), 2))].set_index("tipo")["factor"]
    if f.empty:
        raise ValueError(f"Nivel {nivel} sin factor de recalibración")
    tipos = pd.Series(pd.DatetimeIndex(fechas)).map(calendario()).fillna("normal")
    return tipos.map(f).to_numpy()


def recalibrar_margen(margen, fechas, nivel, hasta=FIN_VALIDACION):
    """Margen x rho(tipo de día); los márgenes no positivos se dejan igual."""
    margen = np.asarray(margen, dtype=float)
    rho = factor_por_fecha(fechas, nivel, hasta)
    return np.where(margen > 0, margen * rho, margen)
