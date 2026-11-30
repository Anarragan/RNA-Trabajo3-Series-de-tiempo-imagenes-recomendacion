"""Cobertura mensual del reporte, 2021-2024: sustenta la exclusión de 2024.

Para cada mes cuenta filas, terminales que reportan, rutas, días con registro,
pasajeros y despachos ORIGEN. Si la caída de 2024 fuera de demanda, las terminales
seguirían reportando con menos pasajeros. Si es de reporte, desaparecen terminales y días.

Entrada: data/mensual/*.csv.gz
Salida:  data/cobertura_mensual.csv
"""
from pathlib import Path

import pandas as pd

BASE = Path(__file__).resolve().parent.parent
CARPETA = BASE / "data" / "mensual"
COLUMNAS = ["TERMINAL", "MUNICIPIO_ORIGEN_RUTA", "MUNICIPIO_DESTINO_RUTA",
            "FECHA_DESPACHO", "TIPO_DESPACHO", "DESPACHOS", "PASAJEROS"]

filas = []
for archivo in sorted(CARPETA.glob("*.csv.gz")):
    df = pd.read_csv(archivo, usecols=COLUMNAS, dtype=str)
    o = df[df["TIPO_DESPACHO"].str.strip().str.upper() == "ORIGEN"]
    filas.append({
        "mes": archivo.name[:7],
        "filas": len(df),
        "filas_origen": len(o),
        "terminales": o["TERMINAL"].nunique(),
        "rutas": o.groupby(["MUNICIPIO_ORIGEN_RUTA", "MUNICIPIO_DESTINO_RUTA"]).ngroups,
        "dias_con_registro": o["FECHA_DESPACHO"].str[:11].nunique(),
        "pasajeros": pd.to_numeric(o["PASAJEROS"], errors="coerce").sum(),
        "despachos": pd.to_numeric(o["DESPACHOS"], errors="coerce").sum(),
    })
    print(f"{archivo.name}: leído", flush=True)

tabla = pd.DataFrame(filas)
mismo_mes_2023 = tabla.set_index("mes")["pasajeros"]
tabla["pasajeros_vs_mismo_mes_2023"] = [
    p / mismo_mes_2023.get(f"2023-{m[5:]}", float("nan")) if m.startswith("2024") else float("nan")
    for m, p in zip(tabla["mes"], tabla["pasajeros"])]
tabla.to_csv(BASE / "data" / "cobertura_mensual.csv", index=False)
print(tabla.to_string(index=False))
