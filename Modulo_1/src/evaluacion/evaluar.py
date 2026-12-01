"""Evaluación final en prueba de todos los modelos disponibles, con las métricas de comun.py.

Uso (desde esta carpeta):  python evaluar.py

Lee las predicciones guardadas (no reentrena nada):
  resultados/modelos_referencia/{ingenuo,sarima}_predicciones.csv   (deterministas)
  resultados/redes/{mlp,gru}_predicciones.csv.gz                     (30 semillas)
Los modelos cuyas predicciones aún no existan se omiten.

En las redes cada métrica se calcula por semilla y se resume con media, desviación,
mejor y peor; los modelos de referencia tienen un solo valor (desviación 0).

Salida en resultados/evaluacion/:
  metricas_agregadas.csv   todas las rutas juntas
  metricas_por_ruta.csv    por ruta (redes: media de las semillas)
  metricas_por_bloque.csv  por bloque del horizonte (días 1-7, 8-14, 15-30)
  error_por_h.csv          MAE, MASE y WAPE por día del horizonte (h = 1..30)
  cobertura_por_tipo.csv   cobertura y pinball del q90 por tipo de día, original y
                           recalibrado (src/recalibracion.py)
  recalibracion_factores.csv          factores por tipo de día y cuantil (historia <= 2023-06-30)
  recalibracion_comparacion.csv       original vs. multiplicativo (elegido) vs. aditivo

Las métricas *_recal usan el q90 recalibrado por tipo de día (sin reentrenar): mismo
pronóstico puntual, el margen se multiplica por el factor del tipo de día.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from comun import (BLOQUES_HORIZONTE, CUANTIL, FIN_VALIDACION, RESULTADOS, RUTA,  # noqa: E402
                   bloque_horizonte, escala_mase, metricas)
import recalibracion as rc  # noqa: E402

SALIDA = RESULTADOS / "evaluacion"
MODELOS = {
    "ingenuo": RESULTADOS / "modelos_referencia" / "ingenuo_predicciones.csv",
    "sarima": RESULTADOS / "modelos_referencia" / "sarima_predicciones.csv",
    "mlp": RESULTADOS / "redes" / "mlp_predicciones.csv.gz",
    "gru": RESULTADOS / "redes" / "gru_predicciones.csv.gz",
}
METRICAS = ["MAE", "RMSE", "MASE", "WAPE", "cobertura_q90", "pinball_q90"]


def cargar(archivo):
    pred = pd.read_csv(archivo, dtype={"origen": str, "destino": str},
                       parse_dates=["fecha_origen", "fecha"])
    if "semilla" not in pred:
        pred["semilla"] = 0
    pred["bloque"] = bloque_horizonte(pred["h"])
    return pred


def por_semilla(pred, por):
    """Métricas de cada semilla, agrupadas por 'por' (lista de columnas, puede ser vacía)."""
    return pd.concat([metricas(g, por or None).assign(semilla=s)
                      for s, g in pred.groupby("semilla")], ignore_index=True)


def recalibrar(pred, variante="multiplicativo"):
    """Misma tabla con el q90 recalibrado por tipo de día."""
    margen = (pred["q90"] - pred["pronostico"]).to_numpy()
    if variante == "multiplicativo":
        nuevo = rc.recalibrar_margen(margen, pred["fecha"], CUANTIL)
    else:   # aditivo: desplazamiento en unidades de la escala del MASE (sensibilidad)
        f = rc.factores(FIN_VALIDACION)
        d = f[np.isclose(f["cuantil"], CUANTIL)].set_index("tipo")["desplazamiento"]
        esc = pred.join(escala_mase(), on=RUTA)["escala_mase"].to_numpy()
        nuevo = margen + pred["fecha"].map(rc.calendario()).map(d).fillna(0).to_numpy() * esc
    return pred.assign(q90=np.maximum(pred["pronostico"].to_numpy() + nuevo, 0))


def cobertura_tipo(pred, modelo, variante):
    ev = pred[pred["faltante"] == 0]
    tipo = ev["fecha"].map(rc.calendario()).fillna("normal")
    u = ev["pasajeros"] - ev["q90"]
    t = pd.DataFrame({"semilla": ev["semilla"], "tipo": tipo, "cubre": u <= 0,
                      "pinball": np.maximum(CUANTIL * u, (CUANTIL - 1) * u)})
    todos = t.assign(tipo="todos")
    r = pd.concat([t, todos]).groupby(["tipo", "semilla"])[["cubre", "pinball"]].mean()
    r = r.groupby("tipo").mean().join(t.groupby("tipo").size().rename("n_por_semilla")
                                      / t["semilla"].nunique())
    return r.reset_index().rename(columns={"cubre": "cobertura_q90", "pinball": "pinball_q90"})         .assign(modelo=modelo, q90=variante)


def main():
    agregadas, rutas, bloques, horizonte, tipos = [], [], [], [], []
    for modelo, archivo in MODELOS.items():
        if not archivo.exists():
            print(f"{modelo}: sin predicciones todavía ({archivo.name}), se omite")
            continue
        pred = cargar(archivo)
        n_sem = pred["semilla"].nunique()

        m = por_semilla(pred, [])[METRICAS]
        res = pd.DataFrame({"media": m.mean(), "desviacion": m.std(ddof=1),
                            "mejor": m.min(), "peor": m.max()}).fillna({"desviacion": 0.0})
        # en la cobertura lo mejor es acercarse al nivel nominal, no el mínimo
        dist = (m["cobertura_q90"] - CUANTIL).abs()
        res.loc["cobertura_q90", ["mejor", "peor"]] = [m["cobertura_q90"][dist.idxmin()],
                                                       m["cobertura_q90"][dist.idxmax()]]
        cal = recalibrar(pred)
        mc = por_semilla(cal, [])[["cobertura_q90", "pinball_q90"]].add_suffix("_recal")
        res = pd.concat([res, pd.DataFrame({"media": mc.mean(), "desviacion": mc.std(ddof=1),
                                            "mejor": mc.min(), "peor": mc.max()})
                         .fillna({"desviacion": 0.0})])
        agregadas.append(res.rename_axis("metrica").reset_index()
                         .assign(modelo=modelo, semillas=n_sem))
        for variante, tabla in [("original", pred), ("multiplicativo", cal),
                                ("aditivo", recalibrar(pred, "aditivo"))]:
            tipos.append(cobertura_tipo(tabla, modelo, variante))
        rutas.append(por_semilla(pred, RUTA).groupby(RUTA)[METRICAS].mean()
                     .reset_index().assign(modelo=modelo))
        b = por_semilla(pred, ["bloque"]).groupby("bloque", observed=True)[METRICAS]
        bloques.append(b.mean().join(b.std(ddof=1).add_suffix("_desv")).reset_index()
                       .assign(modelo=modelo))
        horizonte.append(por_semilla(pred, ["h"]).groupby("h")[["MAE", "MASE", "WAPE"]]
                         .mean().reset_index().assign(modelo=modelo))
        print(f"{modelo}: {n_sem} semilla(s) evaluadas")

    if not agregadas:
        raise SystemExit("No hay predicciones para evaluar")
    SALIDA.mkdir(parents=True, exist_ok=True)
    ag = pd.concat(agregadas)
    ag.to_csv(SALIDA / "metricas_agregadas.csv", index=False)
    pd.concat(rutas).to_csv(SALIDA / "metricas_por_ruta.csv", index=False)
    bl = pd.concat(bloques)
    bl.to_csv(SALIDA / "metricas_por_bloque.csv", index=False)
    pd.concat(horizonte).to_csv(SALIDA / "error_por_h.csv", index=False)
    ti = pd.concat(tipos)
    ti[ti["q90"] != "aditivo"].to_csv(SALIDA / "cobertura_por_tipo.csv", index=False)
    ti[ti["tipo"] == "todos"].pivot(index="modelo", columns="q90",
                                    values=["cobertura_q90", "pinball_q90"])         .to_csv(SALIDA / "recalibracion_comparacion.csv")
    rc.factores(FIN_VALIDACION).to_csv(SALIDA / "recalibracion_factores.csv", index=False)

    print("\nPrueba (jul - dic 2023), todas las rutas (media de las semillas en las redes):")
    print(ag.pivot(index="modelo", columns="metrica", values="media")[METRICAS]
          .round(3).to_string())
    print("\nPor bloque del horizonte (MAE | MASE):")
    for col, dec in (("MAE", 1), ("MASE", 3)):
        print(bl.pivot(index="modelo", columns="bloque", values=col)
              [list(BLOQUES_HORIZONTE)].round(dec).to_string())


if __name__ == "__main__":
    main()
