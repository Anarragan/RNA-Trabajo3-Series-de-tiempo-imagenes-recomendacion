"""Variables exógenas de calendario: una fila por día. preparar_base.py las une a la base.

Todas las variables se conocen con más de 30 días de anticipación (son de calendario).
Las únicas excepciones son las columnas de intervención (restricciones_covid),
que solo sirven para que el modelo no aprenda choques pasados
como demanda normal. En el horizonte de pronóstico valen 0.

Festivos: Código Sustantivo del Trabajo, art. 177, modificado por la Ley 51 de 1983
("Ley Emiliani"). Ley 51 de 1983, art. 1: los festivos de Reyes, San José,
San Pedro y San Pablo, Asunción, Día de la Raza, Todos los Santos e Independencia de
Cartagena, y los religiosos móviles de Ascensión, Corpus Christi y Sagrado Corazón,
se trasladan al lunes siguiente cuando no caen en lunes.

Entradas: data/externos/eventos.csv, data/externos/temporadas_escolares.csv
Salida:   data/externos/festivos_colombia.csv (la lista de festivos queda guardada en el
          repositorio). El calendario completo no se guarda aparte: va dentro de
          data/base_demanda.csv.
"""
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parent.parent
EXTERNOS = BASE / "data" / "externos"
INICIO, FIN = "2021-01-01", "2024-12-31"   # cubre el horizonte después de 2023

FIJOS = {(1, 1): "Año Nuevo", (5, 1): "Día del Trabajo", (7, 20): "Independencia",
         (8, 7): "Batalla de Boyacá", (12, 8): "Inmaculada Concepción", (12, 25): "Navidad"}
TRASLADABLES = {(1, 6): "Reyes Magos", (3, 19): "San José", (6, 29): "San Pedro y San Pablo",
                (8, 15): "Asunción de la Virgen", (10, 12): "Día de la Raza",
                (11, 1): "Todos los Santos", (11, 11): "Independencia de Cartagena"}
# Días después del domingo de Pascua. True significa que se traslada al lunes.
MOVILES = {-3: ("Jueves Santo", False), -2: ("Viernes Santo", False),
           39: ("Ascensión del Señor", True), 60: ("Corpus Christi", True),
           68: ("Sagrado Corazón", True)}


def pascua(anio):
    """Domingo de Pascua, calendario gregoriano (algoritmo de Meeus/Jones/Butcher)."""
    a, b, c = anio % 19, anio // 100, anio % 100
    d, e = divmod(b, 4)
    g = (8 * b + 13) // 25
    h = (19 * a + b - d - g + 15) % 30
    i, k = divmod(c, 4)
    l = (32 + 2 * e + 2 * i - h - k) % 7
    m = (a + 11 * h + 22 * l) // 451
    mes, dia = divmod(h + l - 7 * m + 114, 31)
    return date(anio, mes, dia + 1)


def al_lunes(d):
    return d + timedelta(days=(7 - d.weekday()) % 7)


def festivos(anio):
    filas = [(date(anio, m, d), n) for (m, d), n in FIJOS.items()]
    filas += [(al_lunes(date(anio, m, d)), n) for (m, d), n in TRASLADABLES.items()]
    p = pascua(anio)
    for dias, (n, traslada) in MOVILES.items():
        f = p + timedelta(days=dias)
        filas.append((al_lunes(f) if traslada else f, n))
    return pd.DataFrame(filas, columns=["fecha", "festivo"])


def rachas(mascara):
    """Identificador de cada racha de días consecutivos en True (-1 fuera de racha)."""
    ids = np.full(len(mascara), -1)
    actual = -1
    for i, v in enumerate(mascara):
        if v:
            if i == 0 or not mascara[i - 1]:
                actual += 1
            ids[i] = actual
    return ids


def marcar_rangos(fechas, tabla, inicio="inicio", fin="fin"):
    marca = np.zeros(len(fechas), dtype=int)
    for _, r in tabla.iterrows():
        marca |= ((fechas >= r[inicio]) & (fechas <= r[fin])).to_numpy()
    return marca


# Columnas que van a la base, agrupadas por la hipótesis que prueban (README).
# H1 (día de la semana) usa dia_semana, que ya está en la base; la tendencia de H6
# y la estacionalidad salen de "fecha".
COLUMNAS = {
    "H2 festivos y puentes": ["festivo", "nombre_festivo", "puente", "puente_salida",
                              "puente_retorno"],
    "H3 temporadas escolares": ["receso_escolar"],
    "H4 Semana Santa": ["miercoles_santo", "jueves_santo", "domingo_pascua"],
    "H5 fin de año": ["temporada_fin_anio", "navidad", "anio_nuevo"],
    "H6 pospandemia": ["restricciones_covid"],
}


def construir():
    fechas = pd.date_range(INICIO, FIN, freq="D")
    anios = range(fechas.year.min() - 1, fechas.year.max() + 2)
    fest = pd.concat([festivos(a) for a in anios], ignore_index=True)
    fest["fecha"] = pd.to_datetime(fest["fecha"])
    fest = fest.groupby("fecha")["festivo"].agg(" / ".join).reset_index()

    cal = pd.DataFrame({"fecha": fechas})
    cal["dia_semana"] = fechas.day_of_week + 1                 # 1 = lunes

    # Festivos y puentes
    cal = cal.merge(fest.rename(columns={"festivo": "nombre_festivo"}), on="fecha", how="left")
    cal["festivo"] = cal["nombre_festivo"].notna().astype(int)
    # Puente: racha de 3 o más días seguidos de descanso (sábado, domingo o festivo)
    # que incluye al menos un festivo.
    descanso = ((cal["dia_semana"] >= 6) | (cal["festivo"] == 1)).to_numpy()
    racha = rachas(descanso)
    largo = pd.Series(racha[racha >= 0]).value_counts()
    con_festivo = set(racha[cal["festivo"].to_numpy() == 1])
    puente = np.array([r >= 0 and largo[r] >= 3 and r in con_festivo for r in racha])
    siguiente = np.r_[puente[1:], False]
    cal["puente"] = puente.astype(int)
    cal["puente_salida"] = (~puente & siguiente).astype(int)   # día hábil antes (viernes)
    cal["puente_retorno"] = (puente & ~siguiente).astype(int)  # último día (lunes festivo)

    # Temporada escolar
    esc = pd.read_csv(EXTERNOS / "temporadas_escolares.csv", parse_dates=["inicio", "fin"])
    cal["receso_escolar"] = marcar_rangos(cal["fecha"], esc)

    # Semana Santa
    desfase = (fechas - fechas.year.map(lambda a: pd.Timestamp(pascua(a)))).days
    cal["miercoles_santo"] = (desfase == -4).astype(int)
    cal["jueves_santo"] = (desfase == -3).astype(int)
    cal["domingo_pascua"] = (desfase == 0).astype(int)

    # Evento: restricciones COVID de 2021 (intervención; vale 0 en la prueba)
    ev = pd.read_csv(EXTERNOS / "eventos.csv", parse_dates=["inicio", "fin"])
    cal["restricciones_covid"] = marcar_rangos(
        cal["fecha"], ev[ev["evento"] == "restricciones_covid_2021"])

    # Fin de año: del 15 de diciembre al 15 de enero, con el 25 y el 1 aparte
    md = fechas.month * 100 + fechas.day
    cal["temporada_fin_anio"] = ((md >= 1215) | (md <= 115)).astype(int)
    cal["navidad"] = (md == 1225).astype(int)
    cal["anio_nuevo"] = (md == 101).astype(int)
    # H3 y H5 separadas: el receso de fin de año ya lo marca temporada_fin_anio
    cal.loc[cal["temporada_fin_anio"] == 1, "receso_escolar"] = 0

    columnas = ["fecha"] + [c for grupo in COLUMNAS.values() for c in grupo]
    return cal[columnas], fest[(fest["fecha"] >= INICIO) & (fest["fecha"] <= FIN)]


if __name__ == "__main__":
    calendario, fest = construir()
    fest.to_csv(EXTERNOS / "festivos_colombia.csv", index=False)
    print(f"festivos {INICIO[:4]}-{FIN[:4]}: {len(fest)}")
    print(fest.groupby(fest['fecha'].dt.year).size().to_string())
    print(f"calendario: {calendario.shape[0]} días x {calendario.shape[1]} columnas")
