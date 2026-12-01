"""Respuestas numéricas a las preguntas de negocio del Módulo 1 (P1 a P4).

Uso:  python preguntas.py                 (desde src/negocio)
      python preguntas.py --recalcular    (recalcula los parámetros empíricos por ruta)

No reentrena nada. Lee:
  resultados/redes/<red>_mejor.json, modelos_referencia/sarima_ordenes.csv
                                                 -> mejor red y mejor referencia (MAE de VALIDACIÓN)
  resultados/evaluacion/metricas_agregadas.csv   -> MAE de prueba (solo para el informe)
  resultados/redes/<red>_pronostico_final.csv    -> próximos 30 días (P1, P2), de final.py
  resultados/redes/<red>_predicciones.csv.gz + _margenes.csv.gz        (prueba, P3, P4)
  resultados/modelos_referencia/<ref>_predicciones.csv                 (prueba, P3)
  config/operacion.yaml                          -> parámetros operativos y del análisis
Las fórmulas están en flota.py.

Salida en resultados/negocio/:
  p1_ruta_dia.csv, p1_sistema_dia.csv, p1_sensibilidad_demanda.csv, p1_tornado.csv
  p2_conductores_par.csv
  p3_resultados.csv, p3_decision.csv
  p4_dias.csv
  resumen.json, respuestas.md
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

sys.path.insert(0, str(Path(__file__).resolve().parent))
import flota  # noqa: E402
from comun import (FIN_PRUEBA, FIN_VALIDACION, ORIGENES_VALIDACION, RESULTADOS,  # noqa: E402
                   RUTA, leer_base)
import recalibracion as rc  # noqa: E402

SALIDA = flota.SALIDA
REDES, REFERENCIA = ["mlp", "gru"], ["ingenuo", "sarima"]
BANDERAS = ["festivo", "puente", "puente_salida", "puente_retorno", "receso_escolar",
            "miercoles_santo", "jueves_santo", "domingo_pascua", "temporada_fin_anio",
            "navidad", "anio_nuevo"]
LEER = {"dtype": {"origen": str, "destino": str}, "parse_dates": ["fecha_origen", "fecha"]}
RECALIBRAR = True    # se fija desde config/operacion.yaml (analisis.recalibrar_temporada)


# ---------------------------------------------------------------- modelos y planes
def mae_validacion():
    """MAE de validación (ene-jun 2023) de cada modelo: es el que decide cuál es el mejor.
    Redes: el de la mejor configuración de la búsqueda. SARIMA: media por ruta del orden
    elegido. Ingenuo: se recalcula (no tiene parámetros)."""
    val = {}
    for r in REDES:
        f = RESULTADOS / "redes" / f"{r}_mejor.json"
        if f.exists():
            val[r] = json.loads(f.read_text(encoding="utf-8"))["mae_validacion"]
    f = RESULTADOS / "modelos_referencia" / "sarima_ordenes.csv"
    if f.exists():
        val["sarima"] = pd.read_csv(f)["mae_validacion"].mean()
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "modelos_referencia"))
    import ingenuo_estacional as ing
    p = ing.predecir(leer_base(), ORIGENES_VALIDACION, FIN_VALIDACION)
    p = p[p["faltante"] == 0]
    val["ingenuo"] = (p["pasajeros"] - p["pronostico"]).abs().mean()
    return pd.Series(val)


def mejores():
    """Mejor red y mejor referencia por MAE de VALIDACIÓN (la prueba no elige nada)."""
    val = mae_validacion()
    m = pd.read_csv(RESULTADOS / "evaluacion" / "metricas_agregadas.csv")
    prueba = m[m["metrica"] == "MAE"].set_index("modelo")["media"]
    return (val[val.index.isin(REDES)].idxmin(), val[val.index.isin(REFERENCIA)].idxmin(),
            prueba, val)


def archivo_predicciones(modelo):
    if modelo in REDES:
        return RESULTADOS / "redes" / f"{modelo}_predicciones.csv.gz"
    return RESULTADOS / "modelos_referencia" / f"{modelo}_predicciones.csv"


def archivo_margenes(modelo):
    if modelo in REDES:
        return RESULTADOS / "redes" / f"{modelo}_margenes.csv.gz"
    return RESULTADOS / "modelos_referencia" / f"{modelo}_margenes.csv"


def semilla_representativa(red):
    """La semilla cuyo MAE de prueba es el más cercano a la mediana de las 30."""
    s = pd.read_csv(RESULTADOS / "redes" / f"{red}_semillas.csv")
    return int(s.loc[(s["MAE"] - s["MAE"].median()).abs().idxmin(), "semilla"])


def con_margen(tabla, marg, nivel, hasta=FIN_VALIDACION):
    """Demanda planeada = pronóstico + margen del cuantil 'nivel' (por ruta y semana k).
    Si RECALIBRAR, el margen se multiplica por el factor del tipo de día
    (src/recalibracion.py), estimado con la historia hasta 'hasta'."""
    if nivel == "puntual":
        return tabla["pronostico"].clip(lower=0).to_numpy()
    if "desv" in tabla:                                   # SARIMA: cuantil normal
        margen = (norm.ppf(nivel) * tabla["desv"]).to_numpy()
    else:
        m = marg[np.isclose(marg["cuantil"], nivel)][RUTA + ["k", "margen"]]
        t = tabla[RUTA].assign(k=np.ceil(tabla["h"] / 7).astype(int)).merge(
            m, on=RUTA + ["k"], how="left")
        margen = t["margen"].fillna(0).to_numpy()
    if RECALIBRAR:
        margen = rc.recalibrar_margen(margen, tabla["fecha"], nivel, hasta)
    return np.maximum(tabla["pronostico"].to_numpy() + margen, 0)


def por_semilla(modelo):
    """(semilla, tabla de prueba, márgenes) de cada semilla (una sola en la referencia)."""
    pred = pd.read_csv(archivo_predicciones(modelo), **LEER)
    marg = (pd.read_csv(archivo_margenes(modelo), dtype={"origen": str, "destino": str})
            if archivo_margenes(modelo).exists() else None)
    if "semilla" not in pred:
        yield 0, pred.reset_index(drop=True), marg
        return
    for s, t in pred.groupby("semilla"):
        yield s, t.reset_index(drop=True), marg[marg["semilla"] == s]


# ---------------------------------------------------------------- P1 y P2
def validar_capacidad(op, emp):
    """¿La fórmula de despachos reproduce la operación real? Se aplica a la demanda REAL
    de la prueba (jul-dic 2023) y se compara con los despachos reportados. También mide la
    ocupación observada en el entrenamiento (2021-2022), que sirve de escenario."""
    b = leer_base()
    b = b[b["faltante"] == 0]
    prm = flota.parametros(op, emp)[RUTA + ["clase", "capacidad", "cupo"]]
    t = b.merge(prm, on=RUTA)
    t["despachos_formula"] = np.ceil(t["pasajeros"] / t["cupo"] - 1e-9)
    t["sillas_reales"] = t["despachos"] * t["capacidad"]
    ent = t[t["fecha"] <= pd.Timestamp("2022-12-31")]
    pru = t[(t["fecha"] > FIN_VALIDACION) & (t["fecha"] <= FIN_PRUEBA)]
    por_clase = pru.groupby("clase").agg(
        rutas=("origen", lambda x: x.size), pasajeros=("pasajeros", "sum"),
        despachos_reales=("despachos", "sum"), despachos_formula=("despachos_formula", "sum"),
        sillas_reales=("sillas_reales", "sum"))
    por_clase["rutas"] = pru.groupby("clase").apply(lambda g: g[RUTA].drop_duplicates().shape[0])
    por_clase.loc["TOTAL"] = por_clase.sum()
    por_clase["ocupacion_observada"] = por_clase["pasajeros"] / por_clase["sillas_reales"]
    por_clase["formula_sobre_real"] = por_clase["despachos_formula"] / por_clase["despachos_reales"]
    por_clase.to_csv(SALIDA / "p1_validacion_capacidad.csv")
    occ_ent = ent["pasajeros"].sum() / ent["sillas_reales"].sum()
    return {"ocupacion_observada_entrenamiento": float(occ_ent),
            "ocupacion_observada_prueba": float(por_clase.loc["TOTAL", "ocupacion_observada"]),
            "formula_sobre_real": float(por_clase.loc["TOTAL", "formula_sobre_real"]),
            "por_clase": por_clase.reset_index().to_dict("records")}


def pregunta_1_2(op, emp, red):
    a = op["analisis"]
    q = a["cuantil_plan"]
    archivo = RESULTADOS / "redes" / f"{red}_pronostico_final.csv"
    if not archivo.exists():
        otra = [r for r in REDES if r != red and
                (RESULTADOS / "redes" / f"{r}_pronostico_final.csv").exists()]
        if not otra:
            raise SystemExit("Falta el modelo final: python main.py --modo completo --pasos final")
        print(f"AVISO: no está {archivo.name}; se usa {otra[0]}")
        red, archivo = otra[0], RESULTADOS / "redes" / f"{otra[0]}_pronostico_final.csv"
    pf = pd.read_csv(archivo, **LEER)
    marg = pd.read_csv(RESULTADOS / "redes" / f"{red}_final_margenes.csv",
                       dtype={"origen": str, "destino": str})
    pf["demanda_puntual"] = con_margen(pf, marg, "puntual")
    pf["demanda_plan"] = con_margen(pf, marg, q, hasta=FIN_PRUEBA)
    prm = flota.parametros(op, emp)

    sistemas, resumenes, rutas = [], {}, None
    for plan, col in [("puntual", "demanda_puntual"), (f"q{int(q * 100)}", "demanda_plan")]:
        r, pares, sis = flota.dimensionar(pf.assign(demanda=pf[col]), prm, op)
        sistemas.append(sis.assign(plan=plan))
        resumenes[plan] = flota.resumen(pares, op)
        cols = r[RUTA + ["fecha", "despachos", "vehiculos"]].rename(
            columns={"despachos": f"despachos_{plan}", "vehiculos": f"vehiculos_{plan}"})
        rutas = cols if rutas is None else rutas.merge(cols, on=RUTA + ["fecha"])
        if plan != "puntual":
            pares_plan = pares
    rutas = pf[RUTA + ["fecha", "h", "demanda_puntual", "demanda_plan"]].merge(
        rutas, on=RUTA + ["fecha"]).merge(
        prm[RUTA + ["nombre_origen", "nombre_destino", "clase", "capacidad", "cupo", "ciclo_h",
                    "vueltas"]], on=RUTA)
    rutas.to_csv(SALIDA / "p1_ruta_dia.csv", index=False)
    pd.concat(sistemas).to_csv(SALIDA / "p1_sistema_dia.csv", index=False)

    # P2 por par: conductores en servicio (máximo diario) y plantilla
    c = op["conductores"]
    p2 = pares_plan.groupby("par").agg(vehiculos=("vehiculos", "max"),
                                       en_servicio=("en_servicio", "max"),
                                       segundo_conductor=("segundo", "max"),
                                       ciclo_h=("ciclo_h", "max"))
    p2["plantilla"] = np.ceil(p2["en_servicio"] * 7 / c["dias_trabajo_semana"]
                              / (1 - c["ausentismo"]))
    p2.to_csv(SALIDA / "p2_conductores_par.csv")

    # Sensibilidad: demanda +-x % y cada parámetro operativo +-v %
    filas = []
    for f in a["sensibilidad"]["demanda"]:
        _, pares, _ = flota.dimensionar(pf.assign(demanda=pf["demanda_plan"] * f), prm, op)
        filas.append({"factor_demanda": f, **flota.resumen(pares, op)})
    sens = pd.DataFrame(filas)
    sens.to_csv(SALIDA / "p1_sensibilidad_demanda.csv", index=False)

    v = a["sensibilidad"]["variacion_parametros"]
    base = resumenes[f"q{int(q * 100)}"]["flota"]
    tornado = []
    for nombre in ["demanda"] + flota.FACTORES:
        fila = {"parametro": nombre}
        for lado, f in [("bajo", 1 - v), ("alto", 1 + v)]:
            if nombre == "demanda":
                dem, prm_f = pf["demanda_plan"] * f, prm
            else:
                dem, prm_f = pf["demanda_plan"], flota.parametros(op, emp, {nombre: f})
            _, pares, _ = flota.dimensionar(pf.assign(demanda=dem), prm_f, op)
            fila[f"flota_{lado}"] = flota.resumen(pares, op)["flota"]
        fila["rango"] = abs(fila["flota_alto"] - fila["flota_bajo"])
        tornado.append(fila)
    tornado = pd.DataFrame(tornado).assign(flota_base=base).sort_values("rango", ascending=False)
    tornado.to_csv(SALIDA / "p1_tornado.csv", index=False)

    # Escenario: ocupación observada en el entrenamiento en lugar de la objetivo
    val = validar_capacidad(op, emp)
    f_occ = val["ocupacion_observada_entrenamiento"] / op["ocupacion_objetivo"]
    _, pares_occ, _ = flota.dimensionar(pf.assign(demanda=pf["demanda_plan"]),
                                        flota.parametros(op, emp, {"ocupacion": f_occ}), op)
    val["escenario_ocupacion_observada"] = flota.resumen(pares_occ, op)
    return {"red": red, "inicio": str(pf["fecha"].min().date()), "validacion": val,
            "fin": str(pf["fecha"].max().date()), "resumen": resumenes,
            "sensibilidad": sens.to_dict("records"), "tornado": tornado.to_dict("records"),
            "rutas_segundo_conductor": int(prm["segundo_conductor"].sum()),
            "conductores_ausentismo_alto": flota.resumen(
                pares_plan, op | {"conductores": op["conductores"] | {
                    "ausentismo": op["conductores"]["ausentismo_alto"]}})["conductores"]}


# ---------------------------------------------------------------- P3
def evaluar_plan(tabla, plan, prm):
    t = tabla[RUTA + ["pasajeros", "faltante"]].assign(plan=plan).merge(
        prm[RUTA + ["capacidad", "cupo", "vueltas"]], on=RUTA, how="left")
    t = t[t["faltante"] == 0]
    d_plan = np.ceil(t["plan"] / t["cupo"] - 1e-9)
    v_plan = np.ceil(d_plan / t["vueltas"] - 1e-9)
    v_nec = np.ceil(np.ceil(t["pasajeros"] / t["cupo"] - 1e-9) / t["vueltas"] - 1e-9)
    return {"pasajeros": t["pasajeros"].sum(),
            "sin_atender": np.maximum(t["pasajeros"] - d_plan * t["capacidad"], 0).sum(),
            "vehiculos_dia_plan": v_plan.sum(),
            "vehiculos_dia_sobrantes": np.maximum(v_plan - v_nec, 0).sum(),
            "vehiculos_dia_faltantes": np.maximum(v_nec - v_plan, 0).sum()}


def pregunta_3(op, emp, red, ref):
    a, costos = op["analisis"], op["costos"]
    prm = flota.parametros(op, emp)
    niveles = ["puntual"] + a["cuantiles_plan"]
    filas = []
    for modelo in [ref, red]:
        for s, tabla, marg in por_semilla(modelo):
            for nivel in niveles:
                filas.append({"modelo": modelo, "semilla": s, "nivel": str(nivel),
                              **evaluar_plan(tabla, con_margen(tabla, marg, nivel), prm)})
            print(f"  P3 {modelo} semilla {s}", flush=True)
    res = pd.DataFrame(filas).groupby(["modelo", "nivel"], as_index=False, sort=False).agg(
        semillas=("semilla", "nunique"), pasajeros=("pasajeros", "mean"),
        sin_atender=("sin_atender", "mean"), sin_atender_sd=("sin_atender", "std"),
        vehiculos_dia_plan=("vehiculos_dia_plan", "mean"),
        vehiculos_dia_sobrantes=("vehiculos_dia_sobrantes", "mean"),
        vehiculos_dia_sobrantes_sd=("vehiculos_dia_sobrantes", "std"),
        vehiculos_dia_faltantes=("vehiculos_dia_faltantes", "mean"))
    res["pct_sin_atender"] = 100 * res["sin_atender"] / res["pasajeros"]
    res.to_csv(SALIDA / "p3_resultados.csv", index=False)

    # Costo: pasajero sin atender = múltiplo x tarifa; vehículo-día sobrante = vehículo + conductor
    c_sobra = costos["costo_vehiculo_dia"] + costos["costo_conductor_dia"]
    dec = []
    for m in a["multiplos_costo_faltante"]:
        costo = res.assign(costo=m * costos["tarifa_promedio_por_pasajero"] * res["sin_atender"]
                           + c_sobra * res["vehiculos_dia_sobrantes"])
        for modelo, g in costo.groupby("modelo", sort=False):
            g = g.set_index("nivel")["costo"]
            dec.append({"multiplo": m, "modelo": modelo, "nivel_optimo": g.idxmin(),
                        "costo_optimo": g.min(), "costo_puntual": g["puntual"],
                        "costo_q90": g.get("0.9", np.nan)})
    dec = pd.DataFrame(dec)
    dec.to_csv(SALIDA / "p3_decision.csv", index=False)
    return {"costo_sobrante_vehiculo_dia": c_sobra, "resultados": res.to_dict("records"),
            "decision": dec.to_dict("records")}


# ---------------------------------------------------------------- P4
def pregunta_4(op, emp, red):
    a, costos, c = op["analisis"], op["costos"], op["conductores"]
    origen = pd.Timestamp(a["temporada"]["origen"])
    s = semilla_representativa(red)
    pred = pd.read_csv(archivo_predicciones(red), **LEER)
    t = pred[(pred["semilla"] == s) & (pred["fecha_origen"] == origen)].reset_index(drop=True)
    if t.empty:
        raise SystemExit(f"No hay pronóstico de prueba desde {origen.date()}")
    marg = pd.read_csv(archivo_margenes(red), dtype={"origen": str, "destino": str})
    t["demanda"] = con_margen(t, marg[marg["semilla"] == s], a["cuantil_plan"])

    cal = leer_base().groupby("fecha")[BANDERAS].max()
    cal = cal.reindex(t["fecha"].unique())
    alta = cal.index[cal[a["temporada"]["columna"]] == 1]
    # Semana normal de referencia: los 7 primeros días del horizonte (una semana completa,
    # para que pese igual cada día de la semana). Se reporta qué banderas tiene.
    normal = pd.DatetimeIndex(sorted(t["fecha"].unique()))[:7]
    banderas_normal = {str(d.date()): [b for b in BANDERAS if cal.loc[d, b] == 1]
                       for d in normal if cal.loc[d].sum() > 0}
    prm = flota.parametros(op, emp)
    _, pares, sis = flota.dimensionar(t, prm, op)
    # misma decisión con la demanda real (días faltantes: se deja el plan)
    real = t.assign(demanda=t["pasajeros"].where(t["faltante"] == 0, t["demanda"]))
    _, _, sis_real = flota.dimensionar(real, prm, op)

    sis["tipo"] = np.select([sis["fecha"].isin(alta), sis["fecha"].isin(normal)],
                            ["temporada alta", "normal"], "otro")
    sis = sis.merge(sis_real[["fecha", "vehiculos", "plantilla"]].rename(
        columns={"vehiculos": "vehiculos_real", "plantilla": "plantilla_real"}), on="fecha")
    sis.to_csv(SALIDA / "p4_dias.csv", index=False)

    base = pares[pares["fecha"].isin(normal)].groupby("par")[
        ["vehiculos", "en_servicio", "despachos"]].max()
    pico = pares[pares["fecha"].isin(alta)].merge(base.add_suffix("_normal"), left_on="par",
                                                  right_index=True)
    for col in ["vehiculos", "en_servicio", "despachos"]:
        pico[f"extra_{col}"] = np.maximum(pico[col] - pico[f"{col}_normal"], 0)
    max_extra = pico.groupby("par")[["extra_vehiculos", "extra_en_servicio"]].max()
    extra_vehiculos = int(max_extra["extra_vehiculos"].sum())
    extra_conductores = int(np.ceil(max_extra["extra_en_servicio"] * 7 / c["dias_trabajo_semana"]
                                    / (1 - c["ausentismo"])).sum())
    veh_dias, cond_dias = pico["extra_vehiculos"].sum(), pico["extra_en_servicio"].sum()
    # Costo por opción. Propia: el vehículo se paga todo el año y los conductores también
    # (contrato laboral). Arrendada: vehículo por día + conductores temporales por día.
    # Convenio: la otra empresa pone vehículo y conductor; se paga por despacho.
    por_par = pico.groupby("par").agg(veh=("extra_vehiculos", "max"),
                                      veh_dias=("extra_vehiculos", "sum"),
                                      cond=("extra_en_servicio", "max"),
                                      cond_dias=("extra_en_servicio", "sum"),
                                      despachos=("extra_despachos", "sum"))
    por_par = por_par[por_par["veh_dias"] > 0]
    plant = np.ceil(por_par["cond"] * 7 / c["dias_trabajo_semana"] / (1 - c["ausentismo"]))
    por_par["propia"] = (por_par["veh"] * a["dias_anio"] * costos["costo_vehiculo_dia"]
                         + plant * a["dias_anio"] * costos["costo_conductor_dia"])
    por_par["arrendada"] = (por_par["veh_dias"] * costos["costo_arriendo_vehiculo_dia"]
                            + por_par["cond_dias"] * costos["costo_conductor_dia"])
    por_par["convenio"] = por_par["despachos"] * costos["costo_convenio_por_despacho"]
    por_par["mejor"] = por_par[["propia", "arrendada", "convenio"]].idxmin(axis=1)
    por_par.to_csv(SALIDA / "p4_opciones_par.csv")
    opciones = {k: float(por_par[k].sum()) for k in ["propia", "arrendada", "convenio"]}
    opciones["mixta"] = float(por_par[["propia", "arrendada", "convenio"]].min(axis=1).sum())
    mixta = por_par.groupby("mejor").agg(pares=("veh", "size"), vehiculos=("veh", "sum"),
                                         despachos=("despachos", "sum")).to_dict("index")
    # Precio del convenio por despacho al que la arrendada empataría (sensibilidad)
    equilibrio_convenio = opciones["arrendada"] / max(por_par["despachos"].sum(), 1)
    return {
        "red": red, "semilla": s, "origen": str(origen.date()),
        "dias_temporada": [str(d.date()) for d in alta],
        "dias_normales": [str(d.date()) for d in normal], "banderas_normal": banderas_normal,
        "mixta": mixta, "equilibrio_convenio_por_despacho": float(equilibrio_convenio),
        "conductores_por_opcion": {"propia": extra_conductores, "arrendada": extra_conductores,
                                   "convenio": 0},
        "normal": {"vehiculos_dia_max": int(sis.loc[sis["tipo"] == "normal", "vehiculos"].max()),
                   "plantilla_dia_max": int(sis.loc[sis["tipo"] == "normal", "plantilla"].max())},
        "temporada": {"vehiculos_dia_max": int(sis.loc[sis["tipo"] == "temporada alta",
                                                       "vehiculos"].max()),
                      "plantilla_dia_max": int(sis.loc[sis["tipo"] == "temporada alta",
                                                       "plantilla"].max())},
        "extra_vehiculos": extra_vehiculos, "extra_conductores": extra_conductores,
        "extra_vehiculos_dia": float(veh_dias), "extra_conductores_dia": float(cond_dias),
        "extra_despachos": float(pico["extra_despachos"].sum()),
        "costo_opciones": opciones,
        "recomendada": min({k: v for k, v in opciones.items() if k != "mixta"},
                           key=opciones.get),
        "dias_equilibrio_propia": a["dias_anio"] * costos["costo_vehiculo_dia"]
                                  / costos["costo_arriendo_vehiculo_dia"],
    }


# ---------------------------------------------------------------- informe
def _m(x):
    return f"{x / 1e6:,.1f} M COP"


def _pct(a, b):
    return 100 * (a - b) / b


def _fila(p3, modelo, nivel):
    return next(f for f in p3["resultados"] if f["modelo"] == modelo and f["nivel"] == nivel)


def escribir_respuestas(r, op):
    p1, p3, p4 = r["p1"], r["p3"], r["p4"]
    q = int(op["analisis"]["cuantil_plan"] * 100)
    rp, rq = p1["resumen"]["puntual"], p1["resumen"][f"q{q}"]
    sens = {s["factor_demanda"]: s for s in p1["sensibilidad"]}
    torn = [t for t in p1["tornado"] if t["parametro"] != "demanda"]
    top = torn[0]
    c = op["conductores"]
    v = p1["validacion"]
    red, ref = r["red"], r["ref"]
    recal = ("recalibrado por tipo de día (src/recalibracion.py)" if RECALIBRAR
             else "sin recalibrar")
    lin = [
        "# Preguntas de negocio: resultados (generado por src/negocio/preguntas.py)", "",
        "Selección de modelos por **MAE de validación** (ene-jun 2023); la prueba no elige nada.", "",
        "| Modelo | MAE validación | MAE prueba |", "|---|---|---|"]
    for m in ["ingenuo", "sarima", "mlp", "gru"]:
        if m in r["mae_val"]:
            lin.append(f"| {m} | {r['mae_val'][m]:.1f} | {r['mae'].get(m, float('nan')):.1f} |")
    lin += ["", f"Mejor red: **{red}**. Mejor modelo de referencia: **{ref}**. Cuantil alto de "
            f"planeación: P{q}, {recal}.", "",
            "## P1. Flota", "",
            "Fórmulas (ruta r, día d; D = demanda planeada):", "",
            "- despachos(r,d) = ⌈ D(r,d) / (capacidad_r · ocupación objetivo) ⌉: cada despacho "
            "lleva como máximo las sillas de la clase de vehículo dominante en la ruta, llenas "
            "hasta la ocupación objetivo.",
            "- vueltas_r = ⌊ ventana de operación_r / ciclo_r ⌋, con ciclo_r = 2 · (distancia_r · "
            "tortuosidad / velocidad + tiempo en terminal): cuántas idas y vueltas caben en el "
            "horario de despacho observado (si el ciclo no cabe, el vehículo tarda varios días por vuelta).",
            "- vehículos(par,d) = ⌈ max(despachos ida, despachos regreso) / vueltas ⌉: el vehículo "
            "que sale de A hacia B regresa de B hacia A, así que el par comparte flota y manda "
            "el sentido más cargado.",
            "- Flota del periodo = Σ_par max_d vehículos(par,d).", "",
            f"Horizonte: {p1['inicio']} a {p1['fin']} (modelo final de {p1['red']}, entrenado con "
            "2021-2023). Detalle por ruta y día en `p1_ruta_dia.csv`; por día en `p1_sistema_dia.csv`.", "",
            "| Plan | Flota (vehículos) | Vehículos el día pico | Despachos por día (prom.) | Conductores (plantilla) |",
            "|---|---|---|---|---|",
            f"| Pronóstico puntual | {rp['flota']} | {rp['vehiculos_dia_max']} | {rp['despachos_dia']:.0f} | {rp['conductores']} |",
            f"| Cuantil {q} | {rq['flota']} | {rq['vehiculos_dia_max']} | {rq['despachos_dia']:.0f} | {rq['conductores']} |",
            ""]
    if 0.9 in sens and 1.1 in sens:
        b, lo, hi = rq["flota"], sens[0.9]["flota"], sens[1.1]["flota"]
        lin += [f"**Demanda ±10 %.** Si la demanda real es 10 % menor, la flota baja de {b} a "
                f"{lo} ({_pct(lo, b):+.1f} %); si es 10 % mayor, sube a {hi} "
                f"({_pct(hi, b):+.1f} %). La flota responde casi en proporción a la demanda "
                "(elasticidad cercana a 1); la pequeña diferencia viene de los redondeos hacia "
                "arriba (⌈·⌉): en rutas pequeñas un despacho parcialmente lleno ya exige un "
                "vehículo entero. Un error de ±10 % en el pronóstico es, por tanto, un error de "
                f"unos ±{abs(hi - b):.0f} vehículos.", ""]
    var = int(op["analisis"]["sensibilidad"]["variacion_parametros"] * 100)
    frase = (f"**Parámetro operativo más influyente (±{var} %):** {top['parametro']} "
             f"(flota de {top['flota_bajo']} a {top['flota_alto']})")
    if len(torn) > 1 and torn[1]["rango"] == top["rango"]:
        frase += (f", empatado con {torn[1]['parametro']}: los dos solo entran como producto "
                  "(cupo = capacidad × ocupación), así que su efecto es idéntico.")
    else:
        frase += "."
    lin += [frase + " Le siguen las horas de operación y la velocidad (vía las vueltas por día). "
            "Tabla completa en `p1_tornado.csv`.", "",
            "**Validación de la fórmula con la operación real (prueba jul-dic 2023).** Con la "
            "demanda REAL, la fórmula produce "
            f"{v['formula_sobre_real']:.2f} veces los despachos reportados. La ocupación "
            f"observada fue {v['ocupacion_observada_prueba']:.0%} en la prueba y "
            f"{v['ocupacion_observada_entrenamiento']:.0%} en el entrenamiento, frente al "
            f"{op['ocupacion_objetivo']:.0%} objetivo. La flota calculada corresponde a una "
            "operación más eficiente que la actual (despachos consolidados); si la empresa sigue "
            "operando con la ocupación observada, la flota sería "
            f"{v['escenario_ocupacion_observada']['flota']} vehículos y la plantilla "
            f"{v['escenario_ocupacion_observada']['conductores']} conductores. Detalle por clase "
            "en `p1_validacion_capacidad.csv`.", "",
            "## P2. Conductores", "",
            "- Horas de conducción por par y día = max(despachos de los dos sentidos) × ciclo × "
            "(2 si el trayecto supera 8 h).",
            f"- Horas por turno = min({c['jornada_diaria_h']} h, jornada semanal vigente / "
            f"{c['dias_trabajo_semana']} días). La jornada semanal sigue la Ley 2101 de 2021 "
            "(47 h desde el 15-jul-2023, 46 h desde el 15-jul-2024).",
            "- En servicio(d) = ⌈ horas / horas por turno ⌉; plantilla = ⌈ max_d en servicio × 7 / "
            f"{c['dias_trabajo_semana']} / (1 − ausentismo) ⌉ (descanso de 1 día por semana, CST art. 172).", "",
            f"Plantilla con cuantil {q}: **{rq['conductores']}** conductores "
            f"({rq['conductores'] / rq['flota']:.2f} por vehículo), con ausentismo "
            f"{c['ausentismo']:.1%}; con {c['ausentismo_alto']:.1%}: {p1['conductores_ausentismo_alto']}. "
            "La razón conductores/vehículo es mayor que 1 porque un vehículo puede rodar más "
            "horas que una jornada (dos o más turnos), hay un día de descanso semanal y "
            f"{p1['rutas_segundo_conductor']} rutas con trayecto > {c['horas_trayecto_segundo_conductor']} h "
            "exigen segundo conductor (Resolución 315 de 2013, art. 6). Solo jornada ordinaria; "
            "las horas extra quedan como margen para imprevistos. Detalle en `p2_conductores_par.csv`.", "",
            f"## P3. Pronóstico puntual o cuantil alto (prueba jul-dic 2023, q90 {recal})", "",
            "| Modelo | Plan | Pasajeros sin atender | % | Vehículos-día sobrantes | Vehículos-día planeados |",
            "|---|---|---|---|---|---|"]
    for f in p3["resultados"]:
        if f["nivel"] in ("puntual", "0.9"):
            lin.append(f"| {f['modelo']} | {f['nivel']} | {f['sin_atender']:,.0f} | "
                       f"{f['pct_sin_atender']:.2f} | {f['vehiculos_dia_sobrantes']:,.0f} | "
                       f"{f['vehiculos_dia_plan']:,.0f} |")
    lin += ["", f"Costo de un vehículo-día sobrante: {_m(p3['costo_sobrante_vehiculo_dia'])} "
            "(vehículo + conductor). Costo de un pasajero sin atender: múltiplo × tarifa "
            "(múltiplo 1 = solo el ingreso perdido; > 1 agrega penalidad por servicio y reputación).", "",
            "| Múltiplo | Modelo | Plan óptimo | Costo óptimo | Costo con puntual | Costo con q90 |",
            "|---|---|---|---|---|---|"]
    for d in p3["decision"]:
        lin.append(f"| {d['multiplo']} | {d['modelo']} | {d['nivel_optimo']} | "
                   f"{_m(d['costo_optimo'])} | {_m(d['costo_puntual'])} | {_m(d['costo_q90'])} |")
    rr, fr = _fila(p3, red, "0.9"), _fila(p3, ref, "0.9")
    dec = pd.DataFrame(p3["decision"])
    ah = dec.pivot(index="multiplo", columns="modelo", values="costo_optimo")
    ah = ah[ref] - ah[red]
    pr_ = {x["modelo"]: x for x in r["presupuesto"]}
    texto = (f"**¿Justifica la red su complejidad?** Sí. Con el mismo plan (P{q}) la {red} deja "
             f"{fr['sin_atender'] - rr['sin_atender']:,.0f} pasajeros menos sin atender que el "
             f"{ref} ({_pct(rr['sin_atender'], fr['sin_atender']):+.0f} %) y "
             f"{fr['vehiculos_dia_sobrantes'] - rr['vehiculos_dia_sobrantes']:,.0f} vehículos-día "
             f"sobrantes menos ({_pct(rr['vehiculos_dia_sobrantes'], fr['vehiculos_dia_sobrantes']):+.0f} %): "
             "mejora en los dos lados a la vez. En costo óptimo, el ahorro frente al "
             f"{ref} va de {_m(ah.min())} a {_m(ah.max())} en el semestre según el múltiplo. ")
    if red in pr_ and ref in pr_:
        texto += (f"La mejora cuesta cómputo: {int(pr_[red]['parametros_entrenables']):,} "
                  f"parámetros y {pr_[red]['tiempo_total_s'] / 3600:.1f} h de GPU (búsqueda + 30 "
                  f"semillas) frente a {int(pr_[ref]['parametros_entrenables']):,} parámetros y "
                  f"{pr_[ref]['tiempo_total_s'] / 3600:.1f} h de CPU del {ref}. Reentrenar el "
                  "modelo final una vez al mes toma minutos, despreciable frente al ahorro.")
    opt = dec[dec["modelo"] == red].set_index("multiplo")["nivel_optimo"]
    nom = lambda n: "el pronóstico puntual" if n == "puntual" else f"el P{round(float(n) * 100)}"  # noqa: E731
    cruce = next((m for m in opt.index if opt[m] != "puntual"), None)
    lin += ["", "**¿Puntual o cuantil alto?** Depende del costo relativo de quedarse corto "
            "frente a sobrar. El nivel óptimo es el cuantil crítico del problema del vendedor "
            "de periódicos, τ* = c_corto / (c_corto + c_sobra): a mayor costo de un pasajero "
            f"perdido, más alto el cuantil. Con la {red}, el plan óptimo es "
            + "; ".join(f"{nom(n)} con múltiplo {m:g}" for m, n in opt.items()) + ". "
            + (f"El pronóstico puntual solo conviene si un pasajero perdido vale menos de "
               + ("una tarifa" if cruce == 1 else f"{cruce:g} tarifas") + ". " if cruce else "")
            + f"El P{q} conviene cuando el pasajero perdido vale varias tarifas (reputación, "
            "obligación de servicio, contratos); con el P90 recalibrado se pierde menos del 1 % "
            "de los pasajeros a cambio de más vehículos-día sobrantes. Recomendación: usar el "
            f"cuantil óptimo del múltiplo que la gerencia considere real, y el P{q} como "
            "techo para temporadas.", "", texto]
    o, mx = p4["costo_opciones"], p4["mixta"]
    bn = p4["banderas_normal"]
    lin += ["", "## P4. Temporada alta", "",
            f"Decisión del {p4['origen']} ({p4['red']}, semilla representativa {p4['semilla']}: "
            f"la de MAE mediano entre las 30; P{q} {recal}). Temporada: "
            f"{p4['dias_temporada'][0]} a {p4['dias_temporada'][-1]}; semana normal de "
            f"referencia: {p4['dias_normales'][0]} a {p4['dias_normales'][-1]} (7 días"
            + (f"; días con bandera de calendario: {', '.join(bn)}" if bn else "") + ").", "",
            f"- Vehículos el día pico: normal {p4['normal']['vehiculos_dia_max']}, temporada "
            f"{p4['temporada']['vehiculos_dia_max']} "
            f"({_pct(p4['temporada']['vehiculos_dia_max'], p4['normal']['vehiculos_dia_max']):+.0f} %).",
            f"- Adicionales (por par, sin compartir entre pares): **{p4['extra_vehiculos']} vehículos** "
            f"y **{p4['extra_conductores']} conductores** si la empresa los opera (propia o "
            "arrendada); con convenio no se necesitan conductores propios adicionales. "
            f"Equivale a {p4['extra_vehiculos_dia']:,.0f} vehículos-día y "
            f"{p4['extra_despachos']:,.0f} despachos extra.", "",
            "| Opción | Costo de cubrir la temporada | Conductores adicionales propios |",
            "|---|---|---|",
            f"| Propia (vehículo y conductor pagados todo el año) | {_m(o['propia'])} | {p4['extra_conductores']} |",
            f"| Arrendada (por día, conductores temporales) | {_m(o['arrendada'])} | {p4['extra_conductores']} |",
            f"| Convenio (por despacho) | {_m(o['convenio'])} | 0 |",
            f"| **Mixta (la opción más barata en cada par)** | **{_m(o['mixta'])}** | — |", "",
            "Reparto de la estrategia mixta: " + "; ".join(
                f"{k}: {w['pares']} pares, {w['vehiculos']:.0f} vehículos, {w['despachos']:,.0f} despachos"
                for k, w in mx.items()) + ". Detalle en `p4_opciones_par.csv`.", "",
            "**Recomendación.** Flota propia solo para la demanda base: un vehículo propio sale "
            f"más barato que arrendar si se usa más de {p4['dias_equilibrio_propia']:.0f} días al "
            "año, y la temporada dura unas dos semanas. Para el pico, la estrategia mixta: "
            "convenio en los pares largos (el vehículo hace menos de una vuelta por día y pagar "
            "por despacho sale más barato) y arriendo donde un vehículo hace varias vueltas "
            "diarias. La conclusión depende de costos supuestos: el convenio deja de ser mejor "
            f"que el arriendo, en promedio, si cuesta más de {_m(p4['equilibrio_convenio_por_despacho'])} "
            f"por despacho (supuesto actual: {_m(op['costos']['costo_convenio_por_despacho'])}). "
            "Los convenios deben pactarse antes de la decisión de finales de noviembre, porque "
            "en temporada todas las empresas buscan vehículos.", "",
            "## Limitaciones y cómo se incorporan", "",
            "1. **Solo se registran los pasajeros que abordan en la terminal de origen.** Quien "
            "sube en la vía no aparece, así que la demanda y la flota quedan subestimadas en "
            "rutas con muchas paradas intermedias, y la ocupación observada es una cota inferior. "
            "La ocupación objetivo (menor que 100 %) deja sillas para esos pasajeros; con datos "
            "de recaudo en vía se podría corregir.",
            "2. **El regreso es otra serie.** Cada sentido se pronostica por separado; en la flota "
            "el par (A→B, B→A) comparte vehículos, manda el sentido más cargado del día y el "
            "ciclo incluye ida y vuelta. Cuando los sentidos se desbalancean (salida o retorno "
            "de un puente), el sentido débil viaja con sillas vacías: es el costo real de "
            "reposicionar los vehículos.",
            "3. **La demanda observada está limitada por la oferta.** Si no hubo sillas, el "
            "pasajero no aparece; en los picos el modelo aprende la oferta pasada y subestima. "
            "Por eso se planea con un cuantil alto recalibrado para temporadas. La ocupación "
            f"observada promedio ({v['ocupacion_observada_prueba']:.0%}) no indica saturación "
            "general, aunque sí puede haberla en días pico. Sin registros de pasajeros "
            "rechazados la demanda censurada no se puede corregir del todo.",
            "4. **Supuestos sin norma.** La capacidad del BUS (40), los costos y el ausentismo "
            "alto (6,6 %) son supuestos marcados en `config/operacion.yaml`; su efecto se ve en "
            "el tornado y en el escenario de ocupación observada.", ""]
    (SALIDA / "respuestas.md").write_text("\n".join(lin), encoding="utf-8")


def main(recalcular=False):
    global RECALIBRAR
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")   # consola de Windows
    SALIDA.mkdir(parents=True, exist_ok=True)
    op = flota.cargar_operacion()
    RECALIBRAR = bool(op["analisis"].get("recalibrar_temporada", True))
    emp = flota.parametros_empiricos(op, recalcular)
    red, ref, mae, val = mejores()
    print(f"Mejor red (validación): {red} | mejor referencia (validación): {ref}")
    pres = pd.read_csv(RESULTADOS / "presupuesto.csv").replace(
        {"modelo": {"ingenuo_estacional": "ingenuo"}})
    r = {"red": red, "ref": ref, "mae": mae.round(2).to_dict(),
         "mae_val": val.round(2).to_dict(), "recalibrado": RECALIBRAR,
         "presupuesto": pres.to_dict("records")}
    print("P1 y P2 ...", flush=True)
    r["p1"] = pregunta_1_2(op, emp, red)
    print("P3 ...", flush=True)
    r["p3"] = pregunta_3(op, emp, red, ref)
    print("P4 ...", flush=True)
    r["p4"] = pregunta_4(op, emp, red)
    (SALIDA / "resumen.json").write_text(json.dumps(r, indent=2, default=float), encoding="utf-8")
    escribir_respuestas(r, op)
    print((SALIDA / "respuestas.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    arg = argparse.ArgumentParser()
    arg.add_argument("--recalcular", action="store_true")
    arg.add_argument("--set", action="append", default=[])     # los pasa main.py; no aplica
    arg.add_argument("--config", default=None)
    main(arg.parse_args().recalcular)
