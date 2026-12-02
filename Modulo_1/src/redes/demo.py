"""Modo demostración: entrena una red con parámetros editables en menos de 2 minutos (CPU).

Reduce el tamaño del problema, no las reglas: mismas particiones, mismos orígenes de
prueba y mismas métricas que el experimento completo, pero con
  - las N rutas con más pasajeros en el entrenamiento (demo.rutas),
  - pocas épocas (demo.epocas_max) y un tope de tiempo (demo.tiempo_max_s),
  - sin reajuste con la validación: la red entrenada con 2021-2022 (parada temprana en
    validación) pronostica directamente la prueba, con datos de entrada hasta cada origen.
Se compara con el ingenuo estacional en las mismas rutas y fechas. Sus cifras NO son las
del informe (esas salen del modo completo); sirven para mostrar el flujo y el efecto de
cambiar parámetros.

Configuración de la red: la mejor de la búsqueda (resultados/redes/<familia>_mejor.json) si
demo.usar_mejor es true y existe; si no, demo.config. Lo que se pase con
--set demo.config.<clave>=<valor> se aplica encima en ambos casos.
"""
import json
import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import modelos  # noqa: E402
import preparacion as prep  # noqa: E402
from comun import (FIN_ENTRENAMIENTO, FIN_PRUEBA, HORIZONTE, ORIGENES_PRUEBA,  # noqa: E402
                   RESULTADOS, RUTA, leer_base, metricas)

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "modelos_referencia"))
import ingenuo_estacional  # noqa: E402


def configuracion_red(conf, cambios):
    d = conf["demo"]
    archivo = RESULTADOS / "redes" / f"{d['familia']}_mejor.json"
    if d["usar_mejor"] and archivo.exists():
        cfg, origen = json.loads(archivo.read_text())["config"], f"mejor de la búsqueda ({archivo.name})"
    else:
        cfg, origen = dict(d["config"]), "demo.config de config/modelos.yaml"
    propios = {c.split("=")[0].split(".")[-1] for c in cambios if c.startswith("demo.config.")}
    for k in propios:
        cfg[k] = d["config"][k]
    if propios:
        origen += f" + cambios por línea de comandos: {sorted(propios)}"
    return cfg, origen


def main(conf, cambios=()):
    inicio = time.perf_counter()
    d = conf["demo"]
    familia = d["familia"]
    cfg, origen = configuracion_red(conf, cambios)
    if cfg["ventana"] > prep.LMAX:
        raise SystemExit(f"La ventana no puede superar {prep.LMAX} días")

    datos = prep.subconjunto(prep.cargar(), d["rutas"], FIN_ENTRENAMIENTO)
    print(f"Demo {familia.upper()} | {len(datos['rutas'])} rutas | configuración: {origen}")
    print(f"  {cfg}")

    import busqueda
    mae_val, epoca, n_par, red, _ = busqueda.evaluar(
        familia, cfg, datos, d["semilla"], d["paso_origenes"],
        {"epocas_max": d["epocas_max"], "paciencia": d["paciencia"],
         "tiempo_max": d["tiempo_max_s"]})

    esc = prep.escalador(datos, FIN_ENTRENAMIENTO)
    prueba = prep.ventanas(datos, [prep.indice(datos, t) for t in ORIGENES_PRUEBA],
                           cfg["ventana"], esc, FIN_PRUEBA)
    tabla = prep.a_tabla(datos, prueba, modelos.predecir(red, prueba), esc, FIN_PRUEBA)

    base = leer_base()
    elegidas = pd.MultiIndex.from_tuples(datos["rutas"])
    base = base[pd.MultiIndex.from_frame(base[RUTA]).isin(elegidas)]
    ingenuo = ingenuo_estacional.predecir(base, ORIGENES_PRUEBA,
                                          ORIGENES_PRUEBA[-1] + pd.Timedelta(days=HORIZONTE))
    ingenuo = ingenuo[ingenuo["fecha"] <= FIN_PRUEBA]

    cols = ["MAE", "RMSE", "WAPE"]
    res = pd.concat({f"{familia.upper()} (demo)": metricas(tabla)[cols].iloc[0],
                     "Ingenuo estacional": metricas(ingenuo)[cols].iloc[0]}, axis=1).T
    print(f"\nÉpocas: {epoca} | MAE validación: {mae_val:.2f} | parámetros entrenables: {n_par}"
          f" | dispositivo: {modelos.DISPOSITIVO.type}")
    print(f"Prueba (jul - dic 2023), mismas {len(datos['rutas'])} rutas y fechas:")
    print(res.round(3).to_string())
    print(f"\nTiempo total de la demo: {time.perf_counter() - inicio:.0f} s "
          "(cifras de demostración; las del informe salen de --modo completo)")
