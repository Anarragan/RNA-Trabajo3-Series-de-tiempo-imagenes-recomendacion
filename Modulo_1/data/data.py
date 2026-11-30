"""Descarga el conjunto eh75-8ah6 para el año 2024, un archivo CSV comprimido por mes.

Los archivos quedan en data/mensual junto a los de 2021-2023 (mismo formato).

Uso:
    python data.py prueba   # solo enero de 2024
    python data.py          # los 12 meses de 2024
"""
import csv
import gzip
import os
import pathlib
import sys
import time
from datetime import datetime

import requests
from dotenv import load_dotenv

load_dotenv()
BASE_DIR = pathlib.Path(__file__).parent
CARPETA = BASE_DIR / "mensual"
MANIFIESTO = BASE_DIR / "manifiesto_mensual.csv"
ANIOS = [2024]
API = "https://www.datos.gov.co/api/v3/views/eh75-8ah6"

CAMPOS = """`terminal`, `clase_vehiculo`, `nivel_servicio`, `municipio_origen_ruta`,
`municipio_destino_ruta`, `fecha_despacho`, `hora_despacho`, `tipo_despacho`,
`despachos`, `pasajeros`"""


def pedir(ruta, consulta, **opciones):
    r = requests.post(
        f"{API}/{ruta}",
        json={"query": consulta},
        auth=(os.environ["ID_SODA"], os.environ["SECRET_SODA"]),
        headers={"X-App-Token": os.environ["APP_SODA"]},
        timeout=600,
        **opciones,
    )
    if r.status_code == 429 or r.status_code >= 500:
        r.raise_for_status()  # fallo temporal del servidor: se reintenta
    if not r.ok:
        raise SystemExit(f"Error {r.status_code}: {r.text[:400]}")
    return r


def filtro_mes(anio, mes):
    sig_anio, sig_mes = (anio + 1, 1) if mes == 12 else (anio, mes + 1)
    return (
        f'WHERE `fecha_despacho` >= "{anio}-{mes:02d}-01T00:00:00" :: floating_timestamp '
        f'AND `fecha_despacho` < "{sig_anio}-{sig_mes:02d}-01T00:00:00" :: floating_timestamp'
    )


def contar_filas(archivo):
    with gzip.open(archivo, "rt", encoding="utf-8-sig", newline="") as f:
        return sum(1 for _ in csv.reader(f)) - 1  # sin el encabezado


def descargar_mes(anio, mes):
    destino = CARPETA / f"{anio}-{mes:02d}.csv.gz"
    if destino.exists():
        print(f"{destino.name}: ya existe, se omite")
        return

    donde = filtro_mes(anio, mes)
    esperado = int(pedir("query.json", f"SELECT count(*) AS n {donde}").json()[0]["n"])
    print(f"{anio}-{mes:02d}: se esperan {esperado:,} filas, descargando...", flush=True)

    temporal = destino.with_name(destino.name + ".tmp")
    with pedir("export.csv", f"SELECT {CAMPOS} {donde}", stream=True) as r:
        with gzip.open(temporal, "wb") as f:
            for bloque in r.iter_content(chunk_size=1 << 20):
                f.write(bloque)

    obtenido = contar_filas(temporal)
    if obtenido != esperado:
        raise OSError(f"Incompleto: {obtenido:,} de {esperado:,} filas")
    temporal.replace(destino)

    nuevo = not MANIFIESTO.exists()
    with open(MANIFIESTO, "a", newline="", encoding="utf-8") as f:
        escritor = csv.writer(f)
        if nuevo:
            escritor.writerow(["archivo", "filas", "descargado", "filtro"])
        escritor.writerow([destino.name, obtenido,
                           datetime.now().isoformat(timespec="seconds"), donde])
    print(f"   listo: {destino.stat().st_size / 1e6:.1f} MB")


def descargar_con_reintentos(anio, mes, intentos=5):
    for intento in range(1, intentos + 1):
        try:
            descargar_mes(anio, mes)
            return True
        except (requests.RequestException, OSError, EOFError) as error:
            print(f"{anio}-{mes:02d}: intento {intento} de {intentos} falló ({type(error).__name__})",
                  flush=True)
            if intento < intentos:
                time.sleep(30 * intento)
    return False


if __name__ == "__main__":
    CARPETA.mkdir(parents=True, exist_ok=True)
    meses = [(a, m) for a in ANIOS for m in range(1, 13)]
    if sys.argv[1:] == ["prueba"]:
        meses = meses[:1]
    fallidos = [f"{a}-{m:02d}" for a, m in meses if not descargar_con_reintentos(a, m)]
    if fallidos:
        raise SystemExit(f"Faltan {len(fallidos)} meses: {fallidos}. Ejecute de nuevo más tarde.")
    print("Descarga completa")
    if len(meses) == 1:
        with gzip.open(CARPETA / f"{meses[0][0]}-{meses[0][1]:02d}.csv.gz", "rt", encoding="utf-8-sig") as f:
            print("".join(f.readline() for _ in range(4)))