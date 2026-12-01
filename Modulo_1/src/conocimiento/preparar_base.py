"""Construye la base de demanda: una fila por ruta y día, en un solo CSV.

Suma pasajeros y despachos de los archivos mensuales,
marca faltantes y atípicos, y rellena los faltantes con la mediana
de días anteriores del mismo día de semana. Al final agrega las variables
exógenas de calendario (variables_exogenas.py).

Entrada: data/mensual/AAAA-MM.csv.gz, data/externos/*.csv
Salida:  data/base_demanda.csv  <- archivo que consumen los modelos
"""
from pathlib import Path

import numpy as np
import pandas as pd

import variables_exogenas

BASE = Path(__file__).resolve().parents[2]
CARPETA = BASE / "data" / "mensual"
SALIDA = BASE / "data" / "base_demanda.csv"

# 2024 se excluye por una falla de cobertura del reporte, no de demanda: dejan de reportar
# terminales y días completos (ver src/cobertura_mensual.py -> data/cobertura_mensual.csv)
ANIOS = [2021, 2022, 2023]
RUTAS = []                   # vacío: todas las que cumplan la cobertura mínima
COBERTURA_MINIMA = 0.90      # fracción de días con registro, exigida en ambos sentidos
# La cobertura se mide solo en el entrenamiento: elegir rutas mirando la validación o la
# prueba usaría información que no se conoce el día de la decisión. Las rutas elegidas se
# conservan en todo 2021-2023 aunque después se deterioren (esos días quedan como faltante).
FIN_SELECCION = pd.Timestamp("2022-12-31")   # = FIN_ENTRENAMIENTO de src/comun.py
UMBRAL = 3.5                 # puntaje z robusto para marcar atípicos

RUTA = ["origen", "destino"]
VALORES = ["pasajeros", "despachos"]


def leer_y_agregar():
    columnas = ["MUNICIPIO_ORIGEN_RUTA", "MUNICIPIO_DESTINO_RUTA", "FECHA_DESPACHO",
                "TIPO_DESPACHO", "DESPACHOS", "PASAJEROS"]
    nombres = dict(zip(columnas[:2] + columnas[4:], RUTA + ["despachos", "pasajeros"]))
    partes, calidad = [], {"filas ORIGEN": 0, "filas inválidas": 0, "filas con cero pasajeros": 0}

    archivos = sorted(f for a in ANIOS for f in CARPETA.glob(f"{a}-*.csv.gz"))
    if len(archivos) != 12 * len(ANIOS):
        print(f"AVISO: se encontraron {len(archivos)} meses de {12 * len(ANIOS)}")
    for archivo in archivos:
        df = pd.read_csv(archivo, usecols=columnas, dtype=str)
        df = df[df["TIPO_DESPACHO"].str.strip().str.upper() == "ORIGEN"].rename(columns=nombres)
        df["fecha"] = pd.to_datetime(df["FECHA_DESPACHO"],
                                     format="%Y %b %d %I:%M:%S %p").dt.normalize()
        for c in VALORES:
            df[c] = pd.to_numeric(df[c], errors="coerce")
        invalida = df[VALORES].isna().any(axis=1) | (df[VALORES] < 0).any(axis=1)
        calidad["filas ORIGEN"] += len(df)
        calidad["filas inválidas"] += int(invalida.sum())
        calidad["filas con cero pasajeros"] += int(
            (~invalida & (df["pasajeros"] == 0) & (df["despachos"] > 0)).sum())
        df.loc[invalida, VALORES] = np.nan  # no se convierten en cero ni se suman
        partes.append(df.groupby(RUTA + ["fecha"])[VALORES].sum(min_count=1).reset_index())
        print(f"{archivo.name}: leído", flush=True)

    diario = pd.concat(partes).groupby(RUTA + ["fecha"])[VALORES].sum(min_count=1).reset_index()
    return diario, calidad


def elegir_rutas(diario):
    if RUTAS:
        elegidas = set(RUTAS)
    else:
        dias = len(pd.date_range(f"{min(ANIOS)}-01-01", FIN_SELECCION, freq="D"))
        entrenamiento = diario[diario["fecha"] <= FIN_SELECCION]
        con_dato = entrenamiento.dropna(subset=["pasajeros"]).groupby(RUTA).size()
        cumplen = set(con_dato[con_dato >= COBERTURA_MINIMA * dias].index)
        elegidas = {(o, d) for o, d in cumplen if o != d and (d, o) in cumplen}
    filtrado = diario[pd.MultiIndex.from_frame(diario[RUTA]).isin(list(elegidas))]
    ausentes = elegidas - set(zip(filtrado["origen"], filtrado["destino"]))
    if ausentes or filtrado.empty:
        raise SystemExit(f"Sin datos para las rutas {ausentes or 'elegidas'}")
    return filtrado


def limpiar_ruta(g, calendario):
    g = g.set_index("fecha")[VALORES].reindex(calendario)
    pax, desp = g["pasajeros"].to_numpy(float), g["despachos"].to_numpy(float)
    # Faltante: sin registro, sin despachos, o con despachos pero cero pasajeros en todo el día
    faltante = np.isnan(pax) | (desp <= 0) | ((pax == 0) & (desp > 0))
    atipico = np.zeros(len(g), dtype=bool)
    modelo = np.where(faltante, np.nan, pax)

    for dia in range(7):
        previos = []  # valores observados anteriores del mismo día de la semana
        for i in np.flatnonzero(calendario.dayofweek == dia):
            if faltante[i]:
                if previos:
                    modelo[i] = np.median(previos[-4:])
                continue
            if len(previos) >= 4:
                ventana = np.array(previos[-8:])
                mediana = np.median(ventana)
                mad = np.median(np.abs(ventana - mediana))
                atipico[i] = mad > 0 and 0.6745 * abs(pax[i] - mediana) / mad > UMBRAL
            previos.append(pax[i])
        # Faltantes al inicio de la serie (aún sin días anteriores): mediana de los
        # primeros 4 observados del mismo día de la semana. Solo afecta enero de 2021,
        # dentro del entrenamiento, y evita huecos en las ventanas de rezagos.
        idx = np.flatnonzero(calendario.dayofweek == dia)
        vacios = idx[np.isnan(modelo[idx])]
        observados = pax[idx][~faltante[idx]]
        if len(vacios) and len(observados):
            modelo[vacios] = np.median(observados[:4])

    return pd.DataFrame({
        "fecha": calendario, "dia_semana": calendario.dayofweek + 1,  # 1 = lunes
        "pasajeros": pax, "pasajeros_modelo": modelo, "despachos": desp,
        "faltante": faltante.astype(int), "atipico": atipico.astype(int),
    })


def construir(diario):
    calendario = pd.date_range(f"{min(ANIOS)}-01-01", f"{max(ANIOS)}-12-31", freq="D")
    series = []
    for (origen, destino), g in elegir_rutas(diario).groupby(RUTA):
        s = limpiar_ruta(g, calendario)
        s.insert(0, "destino", destino)
        s.insert(0, "origen", origen)
        series.append(s)
    return pd.concat(series, ignore_index=True)


def agregar_exogenas(base):
    calendario, festivos = variables_exogenas.construir()
    festivos.to_csv(variables_exogenas.EXTERNOS / "festivos_colombia.csv", index=False)
    return base.merge(calendario, on="fecha", how="left", validate="many_to_one")


if __name__ == "__main__":
    diario, calidad = leer_y_agregar()
    base = agregar_exogenas(construir(diario))
    base.to_csv(SALIDA, index=False)

    total = diario.groupby(RUTA).ngroups
    print("\n--- Cifras para el informe ---")
    for nombre, valor in calidad.items():
        print(f"{nombre} (todas las rutas): {valor:,}")
    print(f"rutas en los datos: {total:,} | rutas en la base: {base.groupby(RUTA).ngroups:,}")
    print(f"registros en la base: {len(base):,} | días faltantes: {base['faltante'].sum():,} "
          f"| atípicos: {base['atipico'].sum():,}")
    previos = base[base["fecha"].dt.year < max(ANIOS)]  # sin el año que contiene la prueba
    print(f"\nRutas con más pasajeros antes de {max(ANIOS)}:")
    print(previos.groupby(RUTA)["pasajeros"].sum().nlargest(20).to_string())
    print(f"\nGuardado: {SALIDA}")