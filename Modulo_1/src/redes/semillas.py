"""Reentrenamiento de la mejor configuración con varias semillas y evaluación única en prueba.

Uso:  python semillas.py mlp      python semillas.py gru
      --set semillas.n=10          (cualquier valor de config/modelos.yaml)
      --rapido                     (prueba: 1 semilla, 2 épocas)

Para cada semilla:
  A) Entrena con 2021-2022 y parada temprana en validación (como en la búsqueda). De ahí
     salen la época de parada y los errores de validación por ruta y semana del horizonte
     k = ceil(h/7). Se guarda su cuantil para una grilla de niveles (0.50 ... 0.99), así las
     preguntas de negocio pueden usar cualquier cuantil sin reentrenar.
  B) Reajusta con 2021 - jun 2023 (escalador recalculado con esos datos) durante esa misma
     cantidad de épocas y pronostica la prueba (jul - dic 2023) desde los mismos orígenes
     que el ingenuo y el SARIMA. La prueba se usa solo aquí, una vez por semilla.
  q90 de las tablas: pronóstico + margen del cuantil comun.CUANTIL.

Salida: resultados/redes/<familia>_semillas.csv          (métricas de prueba por semilla)
        resultados/redes/<familia>_resumen.csv           (media, desviación, mejor y peor)
        resultados/redes/<familia>_predicciones.csv.gz   (todas las semillas)
        resultados/redes/<familia>_margenes.csv.gz       (margen por cuantil y semilla)
        fila <familia> en resultados/presupuesto.csv (búsqueda + semillas)
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import modelos  # noqa: E402
import preparacion as prep  # noqa: E402
import configuracion  # noqa: E402
from busqueda import SALIDA, evaluar, parametros_entrenamiento  # noqa: E402
from comun import (CUANTIL, FIN_PRUEBA, FIN_VALIDACION, HORIZONTE,  # noqa: E402
                   ORIGENES_PRUEBA, RUTA, metricas, registrar_presupuesto)


def margenes(tabla_val, niveles):
    """Cuantiles del error y - ŷ en validación por ruta y semana k del horizonte."""
    t = tabla_val[tabla_val["faltante"] == 0].assign(
        k=lambda d: np.ceil(d["h"] / 7).astype(int),
        error=lambda d: d["pasajeros"] - d["pronostico"])
    q = t.groupby(RUTA + ["k"])["error"].quantile(niveles).rename("margen")
    return q.rename_axis(RUTA + ["k", "cuantil"]).reset_index()


def aplicar_margen(tabla, marg, nivel):
    tabla = tabla.assign(k=np.ceil(tabla["h"] / 7).astype(int))
    m = marg[np.isclose(marg["cuantil"], nivel)].drop(columns="cuantil")
    tabla = tabla.merge(m, on=RUTA + ["k"], how="left")
    tabla["q90"] = np.maximum(tabla["pronostico"] + tabla["margen"].fillna(0), 0)
    return tabla.drop(columns=["k", "margen"])


def una_semilla(familia, cfg, datos, semilla, paso, entrenamiento, niveles):
    _, epoca, n_par, _, tabla_val = evaluar(familia, cfg, datos, semilla, paso, entrenamiento)
    marg = margenes(tabla_val, sorted(set(niveles) | {CUANTIL}))

    esc = prep.escalador(datos, FIN_VALIDACION)
    L = cfg["ventana"]
    ent = prep.ventanas(datos, prep.origenes_entrenamiento(datos, FIN_VALIDACION, paso),
                        L, esc, FIN_VALIDACION)
    prueba = prep.ventanas(datos, [prep.indice(datos, t) for t in ORIGENES_PRUEBA],
                           L, esc, FIN_PRUEBA)
    modelos.fijar_semilla(semilla)
    red = modelos.construir(familia, cfg, len(datos["rutas"]), ent, HORIZONTE)
    red, _ = modelos.entrenar(red, cfg, ent, epocas=max(epoca, 1), semilla=semilla,
                              tiempo_max=entrenamiento["tiempo_max"])
    tabla = prep.a_tabla(datos, prueba, modelos.predecir(red, prueba), esc, FIN_PRUEBA)
    return aplicar_margen(tabla, marg, CUANTIL), marg, epoca, n_par


def main(familia, conf, rapido=False):
    n = conf["semillas"]["n"]
    if rapido:
        n, conf["redes"]["epocas_max"] = 1, 2
    mejor = json.loads((SALIDA / f"{familia}_mejor.json").read_text())
    cfg = mejor["config"]
    entrenamiento = parametros_entrenamiento(conf)
    niveles = configuracion.cuantiles(conf)
    datos = prep.cargar()
    inicio = time.perf_counter()

    filas, preds, margs = [], [], []
    for s in range(n):
        t0 = time.perf_counter()
        tabla, marg, epoca, n_par = una_semilla(familia, cfg, datos, s, mejor["paso_origenes"],
                                                entrenamiento, niveles)
        m = metricas(tabla).iloc[0].to_dict()
        filas.append({"semilla": s, "epoca": epoca, **m,
                      "segundos": round(time.perf_counter() - t0, 1)})
        preds.append(tabla.assign(semilla=s))
        margs.append(marg.assign(semilla=s))
        print(f"[{familia}] semilla {s}: MAE {m['MAE']:.2f} | RMSE {m['RMSE']:.2f} | "
              f"WAPE {m['WAPE']:.3f} | q90 {m['cobertura_q90']:.3f}", flush=True)
    segundos = time.perf_counter() - inicio

    res = pd.DataFrame(filas)
    cols = ["MAE", "RMSE", "MASE", "WAPE", "cobertura_q90", "pinball_q90"]
    resumen = pd.DataFrame({"media": res[cols].mean(), "desviacion": res[cols].std(),
                            "mejor": res[cols].min(), "peor": res[cols].max()})
    resumen.loc["cobertura_q90", ["mejor", "peor"]] = [res["cobertura_q90"].max(),
                                                       res["cobertura_q90"].min()]

    res.to_csv(SALIDA / f"{familia}_semillas.csv", index=False)
    resumen.rename_axis("metrica").to_csv(SALIDA / f"{familia}_resumen.csv")
    pd.concat(preds).to_csv(SALIDA / f"{familia}_predicciones.csv.gz", index=False)
    pd.concat(margs).to_csv(SALIDA / f"{familia}_margenes.csv.gz", index=False)
    if not rapido:
        registrar_presupuesto(
            familia, "red neuronal", configuraciones=mejor["intentos"],
            ajustes=mejor["intentos"] + 2 * n, segundos=mejor["segundos_busqueda"] + segundos,
            parametros=n_par, semillas=n,
            nota=f"modelo global; búsqueda bayesiana TPE ({mejor['segundos_busqueda']:.0f} s)"
                 f" + {n} semillas x 2 ajustes ({segundos:.0f} s)")

    print(f"\nPrueba (jul - dic 2023), {n} semillas:")
    print(resumen.round(3).to_string())
    print(f"\nParámetros entrenables: {n_par} | tiempo semillas: {segundos:.0f} s")


if __name__ == "__main__":
    arg = configuracion.argumentos()
    arg.add_argument("familia", choices=list(modelos.ARQUITECTURAS))
    arg.add_argument("--rapido", action="store_true", help="prueba: 1 semilla, 2 épocas")
    a = arg.parse_args()
    main(a.familia, configuracion.cargar(a.set, a.config), a.rapido)
