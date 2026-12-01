"""Respuestas numéricas a las preguntas de negocio del Módulo 1 (P1 a P4).

Uso:  python preguntas.py                 (desde src/negocio)
      python preguntas.py --recalcular    (recalcula los parámetros empíricos por ruta)

No reentrena nada. Lee:
  resultados/evaluacion/metricas_agregadas.csv   -> mejor red y mejor modelo de referencia (MAE)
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
from comun import RESULTADOS, RUTA, leer_base  # noqa: E402

SALIDA = flota.SALIDA
REDES, REFERENCIA = ["mlp", "gru"], ["ingenuo", "sarima"]
BANDERAS = ["festivo", "puente", "puente_salida", "puente_retorno", "receso_escolar",
            "miercoles_santo", "jueves_santo", "domingo_pascua", "temporada_fin_anio",
            "navidad", "anio_nuevo"]
LEER = {"dtype": {"origen": str, "destino": str}, "parse_dates": ["fecha_origen", "fecha"]}


# ---------------------------------------------------------------- modelos y planes
def mejores():
    m = pd.read_csv(RESULTADOS / "evaluacion" / "metricas_agregadas.csv")
    mae = m[m["metrica"] == "MAE"].set_index("modelo")["media"]
    return mae[mae.index.isin(REDES)].idxmin(), mae[mae.index.isin(REFERENCIA)].idxmin(), mae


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


def con_margen(tabla, marg, nivel):
    """Demanda planeada = pronóstico + margen del cuantil 'nivel' (por ruta y semana k)."""
    if nivel == "puntual":
        return tabla["pronostico"].clip(lower=0).to_numpy()
    if "desv" in tabla:                                   # SARIMA: cuantil normal
        return np.maximum(tabla["pronostico"] + norm.ppf(nivel) * tabla["desv"], 0).to_numpy()
    m = marg[np.isclose(marg["cuantil"], nivel)][RUTA + ["k", "margen"]]
    t = tabla[RUTA].assign(k=np.ceil(tabla["h"] / 7).astype(int)).merge(m, on=RUTA + ["k"],
                                                                         how="left")
    return np.maximum(tabla["pronostico"].to_numpy() + t["margen"].fillna(0).to_numpy(), 0)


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
    pf["demanda_plan"] = con_margen(pf, marg, q)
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
    return {"red": red, "inicio": str(pf["fecha"].min().date()),
            "fin": str(pf["fecha"].max().date()), "resumen": resumenes,
            "sensibilidad": sens.to_dict("records"), "tornado": tornado.to_dict("records"),
            "rutas_segundo_conductor": int(prm["segundo_conductor"].sum())}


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
    normal = cal.index[cal.sum(axis=1) == 0]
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
    opciones = {
        "propia": extra_vehiculos * a["dias_anio"] * costos["costo_vehiculo_dia"]
                  + cond_dias * costos["costo_conductor_dia"],
        "arrendada": veh_dias * costos["costo_arriendo_vehiculo_dia"]
                     + cond_dias * costos["costo_conductor_dia"],
        "convenio": pico["extra_despachos"].sum() * costos["costo_convenio_por_despacho"],
    }
    return {
        "red": red, "semilla": s, "origen": str(origen.date()),
        "dias_temporada": [str(d.date()) for d in alta],
        "dias_normales": [str(d.date()) for d in normal],
        "normal": {"vehiculos_dia_max": int(sis.loc[sis["tipo"] == "normal", "vehiculos"].max()),
                   "plantilla_dia_max": int(sis.loc[sis["tipo"] == "normal", "plantilla"].max())},
        "temporada": {"vehiculos_dia_max": int(sis.loc[sis["tipo"] == "temporada alta",
                                                       "vehiculos"].max()),
                      "plantilla_dia_max": int(sis.loc[sis["tipo"] == "temporada alta",
                                                       "plantilla"].max())},
        "extra_vehiculos": extra_vehiculos, "extra_conductores": extra_conductores,
        "extra_vehiculos_dia": float(veh_dias), "extra_conductores_dia": float(cond_dias),
        "extra_despachos": float(pico["extra_despachos"].sum()),
        "costo_opciones": opciones, "recomendada": min(opciones, key=opciones.get),
        "dias_equilibrio_propia": a["dias_anio"] * costos["costo_vehiculo_dia"]
                                  / costos["costo_arriendo_vehiculo_dia"],
    }


# ---------------------------------------------------------------- informe
def _m(x):
    return f"{x / 1e6:,.1f} M COP"


def escribir_respuestas(r, op):
    p1, p3, p4 = r["p1"], r["p3"], r["p4"]
    q = int(op["analisis"]["cuantil_plan"] * 100)
    rp, rq = p1["resumen"]["puntual"], p1["resumen"][f"q{q}"]
    sens = {s["factor_demanda"]: s for s in p1["sensibilidad"]}
    top = p1["tornado"][0] if p1["tornado"][0]["parametro"] != "demanda" else p1["tornado"][1]
    c = op["conductores"]
    lin = [
        "# Preguntas de negocio: resultados (generado por src/negocio/preguntas.py)", "",
        f"Mejor red (MAE de prueba): **{r['red']}**. Mejor modelo de referencia: **{r['ref']}**.",
        f"MAE de prueba: " + ", ".join(f"{k} {v:.1f}" for k, v in r["mae"].items()) + ".", "",
        "## P1. Flota", "",
        f"Horizonte: {p1['inicio']} a {p1['fin']} (modelo final de {p1['red']}, entrenado con "
        "2021-2023). Fórmulas en `src/negocio/flota.py`; detalle por ruta y día en "
        "`p1_ruta_dia.csv`.", "",
        "| Plan | Flota (vehículos) | Vehículos el día pico | Despachos por día (prom.) | Conductores (plantilla) |",
        "|---|---|---|---|---|",
        f"| Pronóstico puntual | {rp['flota']} | {rp['vehiculos_dia_max']} | {rp['despachos_dia']:.0f} | {rp['conductores']} |",
        f"| Cuantil {q} | {rq['flota']} | {rq['vehiculos_dia_max']} | {rq['despachos_dia']:.0f} | {rq['conductores']} |",
        "",
        f"Demanda −10 %: flota {sens.get(0.9, {}).get('flota', '—')}; demanda +10 %: flota "
        f"{sens.get(1.1, {}).get('flota', '—')} (base {rq['flota']}).",
        f"Parámetro operativo más influyente (±{int(op['analisis']['sensibilidad']['variacion_parametros'] * 100)} %): "
        f"**{top['parametro']}** (flota {top['flota_bajo']} a {top['flota_alto']}).", "",
        "## P2. Conductores", "",
        f"Plantilla con cuantil {q}: **{rq['conductores']}** conductores (horas por turno = "
        f"min({c['jornada_diaria_h']} h, jornada semanal vigente / {c['dias_trabajo_semana']} días), "
        f"descanso de 1 día por semana, ausentismo {c['ausentismo']:.0%}). "
        f"Rutas que exigen segundo conductor (trayecto > {c['horas_trayecto_segundo_conductor']} h): "
        f"{p1['rutas_segundo_conductor']}. Detalle por par en `p2_conductores_par.csv`.", "",
        "## P3. Pronóstico puntual o cuantil alto (prueba jul-dic 2023)", "",
        "| Modelo | Plan | Pasajeros sin atender | % | Vehículos-día sobrantes |",
        "|---|---|---|---|---|"]
    for f in p3["resultados"]:
        if f["nivel"] in ("puntual", "0.9"):
            lin.append(f"| {f['modelo']} | {f['nivel']} | {f['sin_atender']:,.0f} | "
                       f"{f['pct_sin_atender']:.2f} | {f['vehiculos_dia_sobrantes']:,.0f} |")
    lin += ["", f"Costo de un vehículo-día sobrante: {_m(p3['costo_sobrante_vehiculo_dia'])} "
            "(vehículo + conductor). Costo de un pasajero sin atender: múltiplo × tarifa.", "",
            "| Múltiplo | Modelo | Plan óptimo | Costo óptimo | Costo puntual |", "|---|---|---|---|---|"]
    for d in p3["decision"]:
        lin.append(f"| {d['multiplo']} | {d['modelo']} | {d['nivel_optimo']} | "
                   f"{_m(d['costo_optimo'])} | {_m(d['costo_puntual'])} |")
    o = p4["costo_opciones"]
    lin += ["", "## P4. Temporada alta", "",
            f"Decisión del {p4['origen']} ({p4['red']}, semilla {p4['semilla']}, cuantil {q}). "
            f"Temporada: {p4['dias_temporada'][0]} a {p4['dias_temporada'][-1]}; semana normal: "
            f"{', '.join(p4['dias_normales'])}.", "",
            f"- Vehículos el día pico: normal {p4['normal']['vehiculos_dia_max']}, temporada "
            f"{p4['temporada']['vehiculos_dia_max']}.",
            f"- Adicionales (por par, sin compartir entre pares): **{p4['extra_vehiculos']} vehículos** "
            f"y **{p4['extra_conductores']} conductores**; {p4['extra_vehiculos_dia']:,.0f} "
            f"vehículos-día y {p4['extra_despachos']:,.0f} despachos extra.",
            f"- Costo de cubrir la temporada: propia {_m(o['propia'])} (se paga todo el año), "
            f"arrendada {_m(o['arrendada'])}, convenio {_m(o['convenio'])}. Más barata: "
            f"**{p4['recomendada']}**.",
            f"- Un vehículo propio sale más barato que arrendar solo si se usa más de "
            f"{p4['dias_equilibrio_propia']:.0f} días al año.", ""]
    (SALIDA / "respuestas.md").write_text("\n".join(lin), encoding="utf-8")


def main(recalcular=False):
    SALIDA.mkdir(parents=True, exist_ok=True)
    op = flota.cargar_operacion()
    emp = flota.parametros_empiricos(op, recalcular)
    red, ref, mae = mejores()
    print(f"Mejor red: {red} | mejor referencia: {ref}")
    r = {"red": red, "ref": ref, "mae": mae.round(2).to_dict()}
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
