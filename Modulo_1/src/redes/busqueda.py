"""Búsqueda de hiperparámetros con optimización bayesiana (Optuna, muestreador TPE).

Uso:  python busqueda.py mlp      python busqueda.py gru
      --set busqueda.intentos=10   (cualquier valor de config/modelos.yaml)
      --rapido                     (prueba: 2 intentos, 2 épocas)

Mismo presupuesto para MLP y GRU: mismo número de intentos, mismo muestreador y semilla,
mismas épocas máximas y paciencia, mismos datos de entrenamiento (2021-2022) y mismo
criterio: MAE en pasajeros en la validación (ene - jun 2023) con los mismos orígenes cada
30 días que el SARIMA.

Espacio de búsqueda (config/modelos.yaml):
  común (mismos rangos):  ventana L, tasa de aprendizaje, optimizador, weight decay,
                          dropout, tamaño de lote, dimensión del embedding de la ruta
  propio de cada red:     capas y unidades (MLP: neuronas por capa; GRU: estado oculto)

Salida: resultados/redes/<familia>_busqueda.csv (todos los intentos)
        resultados/redes/<familia>_mejor.json   (configuración y época elegidas)
        fila <familia> en resultados/presupuesto.csv
"""
import json
import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import modelos  # noqa: E402
import preparacion as prep  # noqa: E402
import configuracion  # noqa: E402
from comun import (FIN_ENTRENAMIENTO, FIN_VALIDACION, HORIZONTE,  # noqa: E402
                   ORIGENES_VALIDACION, RESULTADOS, metricas, registrar_presupuesto)

SALIDA = RESULTADOS / "redes"


def paso_origenes(conf):
    r = conf["redes"]
    return r["paso_origenes_gpu"] if modelos.DISPOSITIVO.type == "cuda" else r["paso_origenes_cpu"]


def espacio(trial, familia, conf):
    c, propio = conf["busqueda"]["comun"], conf["busqueda"][familia]
    cfg = {
        "ventana": trial.suggest_categorical("ventana", conf["redes"]["ventanas"]),
        "lr": trial.suggest_float("lr", *c["lr"], log=True),
        "optimizador": trial.suggest_categorical("optimizador", c["optimizador"]),
        "weight_decay": trial.suggest_float("weight_decay", *c["weight_decay"], log=True),
        "dropout": trial.suggest_float("dropout", *c["dropout"]),
        "lote": trial.suggest_categorical("lote", c["lote"]),
        "emb": trial.suggest_categorical("emb", c["emb"]),
        "capas": trial.suggest_int("capas", *propio["capas"]),
        "unidades": trial.suggest_categorical("unidades", propio["unidades"]),
    }
    return cfg


def evaluar(familia, cfg, datos, semilla, paso, entrenamiento):
    """Entrena con 2021-2022 (parada temprana en validación) y mide en validación.
    'entrenamiento': dict con epocas_max, paciencia y tiempo_max.
    Devuelve MAE, época elegida, parámetros, modelo y tabla de validación."""
    esc = prep.escalador(datos, FIN_ENTRENAMIENTO)
    L = cfg["ventana"]
    ent = prep.ventanas(datos, prep.origenes_entrenamiento(datos, FIN_ENTRENAMIENTO, paso),
                        L, esc, FIN_ENTRENAMIENTO)
    o_val = [prep.indice(datos, t) for t in ORIGENES_VALIDACION]
    val = prep.ventanas(datos, o_val, L, esc, FIN_VALIDACION)
    modelos.fijar_semilla(semilla)
    red = modelos.construir(familia, cfg, len(datos["rutas"]), ent, HORIZONTE)
    red, epoca = modelos.entrenar(red, cfg, ent, val, semilla=semilla, **entrenamiento)
    tabla = prep.a_tabla(datos, val, modelos.predecir(red, val), esc, FIN_VALIDACION)
    return metricas(tabla)["MAE"].iloc[0], epoca, modelos.parametros_entrenables(red), red, tabla


def parametros_entrenamiento(conf):
    r = conf["redes"]
    return {"epocas_max": r["epocas_max"], "paciencia": r["paciencia"],
            "tiempo_max": r["tiempo_max_s"]}


def main(familia, conf, rapido=False):
    if rapido:
        conf["busqueda"]["intentos"], conf["redes"]["epocas_max"] = 2, 2
    if max(conf["redes"]["ventanas"]) > prep.LMAX:
        raise SystemExit(f"Las ventanas no pueden superar {prep.LMAX} días")
    intentos, paso = conf["busqueda"]["intentos"], paso_origenes(conf)
    entrenamiento = parametros_entrenamiento(conf)

    inicio = time.perf_counter()
    datos = prep.cargar()
    filas = []

    def objetivo(trial):
        cfg = espacio(trial, familia, conf)
        t0 = time.perf_counter()
        mae, epoca, n_par, _, _ = evaluar(familia, cfg, datos, conf["busqueda"]["semilla"],
                                          paso, entrenamiento)
        filas.append({"intento": trial.number, **cfg, "mae_validacion": mae, "epoca": epoca,
                      "parametros": n_par, "segundos": round(time.perf_counter() - t0, 1)})
        trial.set_user_attr("epoca", epoca)
        trial.set_user_attr("parametros", n_par)
        print(f"[{familia}] intento {trial.number}: MAE val {mae:.2f} | época {epoca} | "
              f"{n_par} parámetros | {filas[-1]['segundos']} s", flush=True)
        return mae

    import optuna   # aquí y no arriba: la app importa este módulo y no necesita optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    estudio = optuna.create_study(
        direction="minimize",
        sampler=optuna.samplers.TPESampler(seed=conf["busqueda"]["semilla"]))
    estudio.optimize(objetivo, n_trials=intentos)
    segundos = time.perf_counter() - inicio

    mejor = estudio.best_trial
    cfg = espacio(optuna.trial.FixedTrial(mejor.params), familia, conf)
    resumen = {"familia": familia, "config": cfg, "epoca": mejor.user_attrs["epoca"],
               "mae_validacion": mejor.value, "parametros": mejor.user_attrs["parametros"],
               "intentos": intentos, "segundos_busqueda": round(segundos, 1),
               "paso_origenes": paso, "entrenamiento": entrenamiento}

    SALIDA.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(filas).to_csv(SALIDA / f"{familia}_busqueda.csv", index=False)
    (SALIDA / f"{familia}_mejor.json").write_text(json.dumps(resumen, indent=2))
    if not rapido:
        registrar_presupuesto(familia, "red neuronal", configuraciones=intentos,
                              ajustes=intentos, segundos=segundos,
                              parametros=resumen["parametros"], semillas=1,
                              nota=f"búsqueda bayesiana (TPE), paso de orígenes {paso}; "
                                   "falta correr semillas.py")
    print(f"\nMejor {familia}: {cfg} | época {resumen['epoca']} | "
          f"MAE val {mejor.value:.2f} | {segundos:.0f} s en total")


if __name__ == "__main__":
    arg = configuracion.argumentos()
    arg.add_argument("familia", choices=list(modelos.ARQUITECTURAS))
    arg.add_argument("--rapido", action="store_true", help="prueba: 2 intentos, 2 épocas")
    a = arg.parse_args()
    main(a.familia, configuracion.cargar(a.set, a.config), a.rapido)
