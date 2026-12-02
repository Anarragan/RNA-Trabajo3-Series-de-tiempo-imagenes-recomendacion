"""Figuras del Módulo 1 (las mínimas del enunciado y las de las preguntas de negocio).

Uso:  python figuras.py      (desde src/negocio; antes correr preguntas.py)

No reentrena nada: lee la base, las predicciones guardadas y resultados/negocio/.
Salida en resultados/figuras/:
  f1_series_total.png        serie de demanda de las 216 rutas (total) y periodos
  f1_series_rutas.png        series de las 6 rutas con más pasajeros
  f2_descomposicion.png      MSTL: tendencia, estacionalidad semanal y anual (ruta principal)
  f3_pronostico_vs_real.png  pronóstico vs real con banda del cuantil alto (4 rutas, prueba)
  f4_error_horizonte.png     MAE y WAPE por día del horizonte, los 4 modelos
  f5_flota_conductores.png   flota y conductores por día, próximos 30 días (P1, P2)
  f6_sensibilidad.png        flota vs demanda y tornado de parámetros operativos (P1)
  f7_valor_pronostico.png    pasajeros sin atender vs vehículos-día sobrantes (P3)
  f8_temporada_alta.png      flota diaria en temporada alta vs semana normal (P4)
  f9_curva_aprendizaje.png   pérdida por época de las redes (si existen <red>_curva.csv)
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from statsmodels.tsa.seasonal import MSTL  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import flota  # noqa: E402
import preguntas as pq  # noqa: E402
import recalibracion as rc  # noqa: E402
from comun import (FIN_ENTRENAMIENTO, FIN_PRUEBA, FIN_VALIDACION, RESULTADOS,  # noqa: E402
                   RUTA, leer_base)

FIG = RESULTADOS / "figuras"
NEG = flota.SALIDA
TINTA, TINTA2, REJILLA, FONDO = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
COLOR = {"ingenuo": "#2a78d6", "sarima": "#eb6834", "mlp": "#1baf7a", "gru": "#eda100"}
NOMBRE = {"ingenuo": "Ingenuo estacional", "sarima": "SARIMA", "mlp": "MLP", "gru": "GRU"}
AZUL, NARANJA = "#2a78d6", "#eb6834"

plt.rcParams.update({
    "figure.facecolor": FONDO, "axes.facecolor": FONDO, "savefig.facecolor": FONDO,
    "axes.edgecolor": REJILLA, "axes.labelcolor": TINTA2, "axes.titlecolor": TINTA,
    "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "axes.labelsize": 9, "xtick.color": TINTA2, "ytick.color": TINTA2,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "axes.grid": True, "grid.color": REJILLA,
    "grid.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False,
    "lines.linewidth": 2, "legend.frameon": False, "legend.fontsize": 8,
    "font.size": 9, "text.color": TINTA,
})


def guardar(fig, nombre, titulo=None):
    if titulo:
        fig.suptitle(titulo, x=0.01, ha="left", fontsize=13, fontweight="bold", color=TINTA)
    fig.savefig(FIG / nombre, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("  ", nombre)


def miles(ax, eje="y"):
    f = matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:,.0f}".replace(",", "."))
    (ax.yaxis if eje == "y" else ax.xaxis).set_major_formatter(f)


def periodos(ax):
    """Sombras de validación y prueba."""
    ax.axvspan(FIN_ENTRENAMIENTO, FIN_VALIDACION, color=REJILLA, alpha=0.5, lw=0)
    ax.axvspan(FIN_VALIDACION, FIN_PRUEBA, color=REJILLA, alpha=1.0, lw=0)


def etiqueta_final(ax, x, y, texto, color):
    ax.annotate(texto, (x, y), xytext=(4, 0), textcoords="offset points", va="center",
                fontsize=8, color=TINTA2)
    ax.plot([x], [y], "o", ms=4, color=color)


# ---------------------------------------------------------------- datos comunes
def nombres():
    p = pd.read_csv(flota.PARAMETROS, dtype={"origen": str, "destino": str})
    return {(o, d): f"{a} → {b}" for o, d, a, b in
            p[RUTA + ["nombre_origen", "nombre_destino"]].itertuples(index=False)}


def rutas_principales(base, n):
    ent = base[base["fecha"] <= FIN_ENTRENAMIENTO]
    return list(ent.groupby(RUTA)["pasajeros"].sum().nlargest(n).index)


# ---------------------------------------------------------------- F1, F2
def f1(base, nom):
    tot = base.groupby("fecha")["pasajeros_modelo"].sum()
    fig, ax = plt.subplots(figsize=(11, 3.6))
    periodos(ax)
    ax.plot(tot.index, tot, color=AZUL, lw=0.6, alpha=0.35)
    ax.plot(tot.index, tot.rolling(7, center=True).mean(), color=AZUL, lw=2)
    for x, t in [(pd.Timestamp("2022-01-01"), "Entrenamiento"),
                 (FIN_ENTRENAMIENTO + pd.Timedelta(days=10), "Validación"),
                 (FIN_VALIDACION + pd.Timedelta(days=10), "Prueba")]:
        ax.text(x, ax.get_ylim()[1] * 0.97, t, fontsize=8, color=TINTA2, va="top")
    ax.set_ylabel("Pasajeros por día")
    miles(ax)
    guardar(fig, "f1_series_total.png",
            "Demanda diaria total de las 216 rutas (línea: media móvil de 7 días)")

    top = rutas_principales(base, 6)
    fig, axs = plt.subplots(3, 2, figsize=(11, 7), sharex=True)
    for ax, r in zip(axs.ravel(), top):
        s = base[(base["origen"] == r[0]) & (base["destino"] == r[1])].set_index("fecha")
        periodos(ax)
        ax.plot(s.index, s["pasajeros"], color=AZUL, lw=0.5, alpha=0.35)
        ax.plot(s.index, s["pasajeros_modelo"].rolling(7, center=True).mean(), color=AZUL, lw=1.6)
        ax.set_title(nom[r], fontsize=9)
        miles(ax)
    for ax in axs[:, 0]:
        ax.set_ylabel("Pasajeros por día")
    guardar(fig, "f1_series_rutas.png", "Demanda diaria de las 6 rutas con más pasajeros")


def f2(base, nom):
    r = rutas_principales(base, 1)[0]
    s = base[(base["origen"] == r[0]) & (base["destino"] == r[1])].set_index("fecha")[
        "pasajeros_modelo"].asfreq("D")
    d = MSTL(s, periods=(7, 365)).fit()
    partes = [("Serie observada", d.observed), ("Tendencia", d.trend),
              ("Estacionalidad semanal (7 días)", d.seasonal["seasonal_7"]),
              ("Estacionalidad anual (365 días)", d.seasonal["seasonal_365"]),
              ("Residuo", d.resid)]
    fig, axs = plt.subplots(5, 1, figsize=(11, 9), sharex=True)
    for ax, (t, y) in zip(axs, partes):
        ax.plot(y.index, y, color=AZUL, lw=0.8 if t in ("Serie observada", "Residuo") else 1.6)
        ax.set_title(t, fontsize=9)
        miles(ax)
    # zoom de la semana: un recuadro con el perfil promedio por día de la semana
    sem = d.seasonal["seasonal_7"].groupby(d.seasonal.index.day_of_week).mean()
    ins = axs[2].inset_axes([0.83, 0.1, 0.16, 0.8])
    ins.bar(range(7), sem.values, color=AZUL, width=0.7)
    ins.set_xticks(range(7), list("LMMJVSD"), fontsize=7)
    ins.tick_params(labelsize=6)
    ins.grid(False)
    guardar(fig, "f2_descomposicion.png", f"Descomposición MSTL de {nom[r]} (pasajeros por día)")


# ---------------------------------------------------------------- F3, F4
def f3(base, nom, red, ref):
    top = rutas_principales(base, 4)
    s = pq.semilla_representativa(red)
    pr = pd.read_csv(pq.archivo_predicciones(red), **pq.LEER)
    pr = pr[pr["semilla"] == s]
    pf = pd.read_csv(pq.archivo_predicciones(ref), **pq.LEER)
    fig, axs = plt.subplots(4, 1, figsize=(11, 10), sharex=True)
    for ax, r in zip(axs, top):
        a = pr[(pr["origen"] == r[0]) & (pr["destino"] == r[1])].sort_values("fecha")
        b = pf[(pf["origen"] == r[0]) & (pf["destino"] == r[1])].sort_values("fecha")
        real = a["pasajeros"].where(a["faltante"] == 0)
        q90 = a["q90"]
        if pq.RECALIBRAR:      # banda del q90 recalibrado por tipo de día (la que se usa)
            q90 = np.maximum(a["pronostico"] + rc.recalibrar_margen(
                (a["q90"] - a["pronostico"]).to_numpy(), a["fecha"], 0.9), 0)
        ax.fill_between(a["fecha"], a["pronostico"], q90, color=COLOR[red], alpha=0.18,
                        lw=0, label=f"Banda {NOMBRE[red]} hasta el cuantil 90"
                        + (" recalibrado" if pq.RECALIBRAR else ""))
        ax.plot(b["fecha"], b["pronostico"], color=COLOR[ref], lw=1.4, label=NOMBRE[ref])
        ax.plot(a["fecha"], a["pronostico"], color=COLOR[red], lw=1.6, label=NOMBRE[red])
        ax.plot(a["fecha"], real, color=TINTA, lw=0.9, label="Real")
        for o in a["fecha_origen"].unique():
            ax.axvline(o, color=TINTA2, lw=0.6, ls=":")
        ax.set_title(nom[r], fontsize=9)
        ax.set_ylabel("Pasajeros")
        miles(ax)
    axs[0].legend(ncol=4, loc="upper left", bbox_to_anchor=(0, 1.35))
    axs[-1].xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    guardar(fig, "f3_pronostico_vs_real.png",
            f"Pronóstico vs. demanda real en prueba (jul–dic 2023; {NOMBRE[red]} semilla {s}; "
            "líneas punteadas: días de decisión)")


def f4():
    e = pd.read_csv(RESULTADOS / "evaluacion" / "error_por_h.csv")
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.8))
    for ax, met, et in [(axs[0], "MAE", "MAE (pasajeros)"), (axs[1], "WAPE", "WAPE")]:
        for m, g in e.groupby("modelo"):
            ax.plot(g["h"], g[met], color=COLOR[m], marker="o", ms=3, label=NOMBRE[m])
            etiqueta_final(ax, g["h"].iloc[-1], g[met].iloc[-1], NOMBRE[m], COLOR[m])
        ax.set_xlabel("Día del horizonte (h)")
        ax.set_title(et, fontsize=10)
        ax.set_xlim(0.5, 35)
        ax.set_xticks([1, 7, 14, 21, 30])
    axs[1].yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, decimals=0))
    axs[0].legend(loc="upper left")
    guardar(fig, "f4_error_horizonte.png", "Error según el horizonte, prueba jul–dic 2023")


# ---------------------------------------------------------------- F5 a F8 (negocio)
def f5(res):
    s = pd.read_csv(NEG / "p1_sistema_dia.csv", parse_dates=["fecha"])
    planes = list(s["plan"].unique())
    color = dict(zip(planes, [AZUL, NARANJA]))
    texto = {p: ("Pronóstico puntual" if p == "puntual" else f"Cuantil {p[1:]}") for p in planes}
    fig, axs = plt.subplots(1, 3, figsize=(13, 3.8), sharex=True)
    for ax, col, t in [(axs[0], "vehiculos", "Vehículos en operación"),
                       (axs[1], "en_servicio", "Conductores en servicio"),
                       (axs[2], "plantilla", "Conductores de plantilla (descansos y ausentismo)")]:
        for p, g in s.groupby("plan", sort=False):
            ax.plot(g["fecha"], g[col], color=color[p], marker="o", ms=3, label=texto[p])
        ax.set_title(t, fontsize=10)
        miles(ax)
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
        ax.tick_params(axis="x", rotation=45)
    axs[0].legend(loc="lower left")
    p1 = res["p1"]
    guardar(fig, "f5_flota_conductores.png",
            f"Flota y conductores requeridos por día, {p1['inicio']} a {p1['fin']} "
            f"(modelo final {NOMBRE[p1['red']]})")


def f6(res):
    sens = pd.read_csv(NEG / "p1_sensibilidad_demanda.csv")
    tor = pd.read_csv(NEG / "p1_tornado.csv").iloc[::-1]
    fig, axs = plt.subplots(1, 2, figsize=(12, 4), gridspec_kw={"width_ratios": [1, 1.3]})
    ax = axs[0]
    ax.plot(sens["factor_demanda"] * 100 - 100, sens["flota"], color=AZUL, marker="o", ms=6)
    for x, y in zip(sens["factor_demanda"] * 100 - 100, sens["flota"]):
        ax.annotate(f"{y:,.0f}".replace(",", "."), (x, y), xytext=(0, 8),
                    textcoords="offset points", ha="center", fontsize=8, color=TINTA2)
    ax.set_xlabel("Variación de la demanda frente al pronóstico (%)")
    ax.set_ylabel("Flota requerida (vehículos)")
    ax.set_title("Flota frente a la demanda", fontsize=10)
    miles(ax)

    ax = axs[1]
    base = tor["flota_base"].iloc[0]
    v = int(res_variacion(res) * 100)
    y = np.arange(len(tor))
    ax.barh(y - 0.18, tor["flota_bajo"] - base, height=0.34, color=AZUL, label=f"Parámetro −{v} %")
    ax.barh(y + 0.18, tor["flota_alto"] - base, height=0.34, color=NARANJA, label=f"Parámetro +{v} %")
    etiquetas = {"demanda": "Demanda", "capacidad": "Capacidad del vehículo",
                 "ocupacion": "Ocupación objetivo", "velocidad": "Velocidad media",
                 "tortuosidad": "Factor de tortuosidad", "tiempo_terminal": "Tiempo en terminal",
                 "horas": "Horas de operación"}
    ax.set_yticks(y, [etiquetas.get(p, p) for p in tor["parametro"]])
    ax.axvline(0, color=TINTA2, lw=1)
    ax.set_xlabel(f"Cambio en la flota frente a la base ({base:,.0f} vehículos)".replace(",", "."))
    ax.set_title(f"Sensibilidad a cada parámetro (±{v} %)", fontsize=10)
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower right")
    guardar(fig, "f6_sensibilidad.png", "Sensibilidad de la flota requerida (cuantil del plan)")


def res_variacion(res):
    return flota.cargar_operacion()["analisis"]["sensibilidad"]["variacion_parametros"]


def f7(res):
    r = pd.read_csv(NEG / "p3_resultados.csv", dtype={"nivel": str})
    d = pd.read_csv(NEG / "p3_decision.csv", dtype={"nivel_optimo": str})
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.2))
    ax = axs[0]
    for m, g in r.groupby("modelo", sort=False):
        ax.plot(g["vehiculos_dia_sobrantes"], g["sin_atender"], color=COLOR[m], marker="o",
                ms=5, label=NOMBRE[m])
        for _, f in g.iterrows():
            if f["nivel"] in ("puntual", "0.5", "0.9", "0.99"):
                t = "puntual" if f["nivel"] == "puntual" else f"q{float(f['nivel']) * 100:.0f}"
                ax.annotate(t, (f["vehiculos_dia_sobrantes"], f["sin_atender"]), xytext=(5, 4),
                            textcoords="offset points", fontsize=8, color=TINTA2)
    ax.set_xlabel("Vehículos-día sobrantes")
    ax.set_ylabel("Pasajeros sin atender")
    ax.set_title("Lo que cuesta cada plan (prueba jul–dic 2023)", fontsize=10)
    miles(ax)
    miles(ax, "x")
    ax.legend()
    ax = axs[1]
    for i, (m, g) in enumerate(d.groupby("modelo", sort=False)):
        ax.plot(g["multiplo"], g["costo_optimo"] / 1e9, color=COLOR[m], marker="o", ms=5,
                label=f"{NOMBRE[m]}, mejor cuantil")
        ax.plot(g["multiplo"], g["costo_puntual"] / 1e9, color=COLOR[m], ls="--", lw=1.2,
                label=f"{NOMBRE[m]}, pronóstico puntual")
        for _, f in g.iterrows():
            t = ("puntual" if f["nivel_optimo"] == "puntual"
                 else f"q{float(f['nivel_optimo']) * 100:.0f}")
            ax.annotate(t, (f["multiplo"], f["costo_optimo"] / 1e9),
                        xytext=(-10, 7) if i == 0 else (10, -12),
                        textcoords="offset points", ha="center", fontsize=7, color=TINTA2)
    ax.set_xscale("log", base=2)
    ax.set_xticks(d["multiplo"].unique(), [f"{x:g}" for x in d["multiplo"].unique()])
    ax.set_xlabel("Costo de un pasajero sin atender (múltiplos de la tarifa)")
    ax.set_ylabel("Costo total (miles de millones COP)")
    ax.set_title("Costo con el cuantil óptimo (etiqueta) vs. puntual", fontsize=10)
    ax.legend(fontsize=7)
    guardar(fig, "f7_valor_pronostico.png", "Valor del pronóstico: puntual o cuantil alto")


def f8(res):
    p4 = res["p4"]
    s = pd.read_csv(NEG / "p4_dias.csv", parse_dates=["fecha"])
    fig, ax = plt.subplots(figsize=(11, 4))
    for tipo, color, t in [("normal", AZUL, "Semana normal"),
                           ("temporada alta", NARANJA, "Temporada alta")]:
        g = s[s["tipo"] == tipo]
        if len(g):
            ax.axvspan(g["fecha"].min() - pd.Timedelta(hours=12),
                       g["fecha"].max() + pd.Timedelta(hours=12), color=color, alpha=0.08, lw=0)
            ax.text(g["fecha"].min(), 0.02, t, transform=ax.get_xaxis_transform(), fontsize=8,
                    color=TINTA2)
    ax.plot(s["fecha"], s["vehiculos"], color=AZUL, marker="o", ms=4, label="Plan (cuantil alto)")
    ax.plot(s["fecha"], s["vehiculos_real"], color=TINTA, lw=1, marker="o", ms=3,
            label="Necesarios con la demanda real")
    ax.axhline(p4["normal"]["vehiculos_dia_max"], color=TINTA2, lw=1, ls="--")
    ax.set_ylabel("Vehículos en operación")
    miles(ax)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
    ax.legend(loc="upper left")
    ax.set_title(f"+{p4['extra_vehiculos']} vehículos y +{p4['extra_conductores']} conductores "
                 "frente a la semana normal; recomendada: mixta (convenio + arriendo por par)",
                 fontsize=9, color=TINTA2, fontweight="normal")
    guardar(fig, "f8_temporada_alta.png",
            f"Temporada de fin de año 2023 (decisión del {p4['origen']})")


def f9():
    curvas = {r: RESULTADOS / "redes" / f"{r}_curva.csv" for r in pq.REDES}
    curvas = {r: pd.read_csv(f) for r, f in curvas.items() if f.exists()}
    if not curvas:
        return
    fig, axs = plt.subplots(1, len(curvas), figsize=(5.5 * len(curvas), 3.6), squeeze=False)
    for ax, (r, c) in zip(axs[0], curvas.items()):
        ax.plot(c["epoca"], c["perdida_entrenamiento"], color=COLOR[r], label="Entrenamiento")
        ax.plot(c["epoca"], c["perdida_validacion"], color=COLOR[r], ls="--", label="Validación")
        p = c[c["parada"] == 1]
        ax.axvline(p["epoca"].iloc[0], color=TINTA2, lw=1, ls=":")
        ax.set_title(f"{NOMBRE[r]} (época conservada {p['epoca'].iloc[0]})", fontsize=10)
        ax.set_xlabel("Época")
        ax.set_ylabel("Pérdida L1 (escalada)")
        ax.legend()
    guardar(fig, "f9_curva_aprendizaje.png", "Curva de aprendizaje del modelo final")



# ---------------------------------------------------------------- F10 a F13 (figuras comunes)
def f10():
    """Diagrama de arquitectura de cada red final: capas, dimensiones, activación, parámetros."""
    arqs = {r: RESULTADOS / "redes" / f"{r}_arquitectura.csv" for r in pq.REDES}
    arqs = {r: pd.read_csv(f) for r, f in arqs.items() if f.exists()}
    if not arqs:
        return
    fig, axs = plt.subplots(1, len(arqs), figsize=(6.2 * len(arqs), 7.5), squeeze=False)
    for ax, (r, a) in zip(axs[0], arqs.items()):
        mejor = json.loads((RESULTADOS / "redes" / f"{r}_mejor.json").read_text(encoding="utf-8"))
        cfg = mejor["config"]
        a = a[~a["tipo"].isin(["ReLU", "Dropout"])].reset_index(drop=True)
        n = len(a)
        ax.set_xlim(0, 1)
        ax.set_ylim(-0.6, n + 0.2)
        ax.axis("off")
        for i, f in a.iterrows():
            yv = n - 1 - i
            entrada = f["tipo"] == "Entrada"
            ax.add_patch(matplotlib.patches.FancyBboxPatch(
                (0.08, yv - 0.32), 0.84, 0.64, boxstyle="round,pad=0.02",
                fc="#e8eef7" if entrada else COLOR[r], ec=TINTA2, alpha=1 if entrada else 0.35))
            nombre = f["capa"].replace("entrada_", "entrada: ")
            act = ""
            if f["tipo"] == "Linear" and i < n - 1:
                act = " + ReLU + Dropout"
            if f["tipo"] == "GRU":
                act = f" ({cfg['capas']} capas, tanh/σ)"
            ax.text(0.5, yv + 0.08, f"{nombre}  [{f['tipo']}{act}]", ha="center", fontsize=8.5,
                    color=TINTA)
            ax.text(0.5, yv - 0.17, f"salida {f['salida']}   ·   {int(f['parametros']):,} parámetros",
                    ha="center", fontsize=7.5, color=TINTA2)
            if i < n - 1 and not (entrada and a.loc[i + 1, "tipo"] == "Entrada"):
                ax.annotate("", (0.5, yv - 0.68), (0.5, yv - 0.34),
                            arrowprops=dict(arrowstyle="->", color=TINTA2, lw=0.8))
        ax.set_title(f"{NOMBRE[r]}: {mejor['parametros']:,} parámetros entrenables\n"
                     f"ventana {cfg['ventana']} días · {cfg['capas']}×{cfg['unidades']} unidades · "
                     f"dropout {cfg['dropout']:.2f} · {cfg['optimizador']} lr {cfg['lr']:.1e}",
                     fontsize=9)
    fig.text(0.5, 0.01, "Salida: 30 pasajeros escalados (días t+1..t+30), activación lineal; "
             "la escala por ruta se deshace antes de evaluar. Entrada pasada: pasajeros + "
             "calendario de cada día de la ventana; futura: calendario de los 30 días.",
             ha="center", fontsize=8, color=TINTA2)
    guardar(fig, "f10_arquitectura.png", "Arquitectura de las redes finales")


def f11():
    """Desempeño en validación de las configuraciones probadas en la búsqueda bayesiana."""
    bus = {r: RESULTADOS / "redes" / f"{r}_busqueda.csv" for r in pq.REDES}
    bus = {r: pd.read_csv(f) for r, f in bus.items() if f.exists()}
    if not bus:
        return
    fig, axs = plt.subplots(1, 3, figsize=(14, 4))
    for r, b in bus.items():
        axs[0].plot(b["intento"], b["mae_validacion"], "o", color=COLOR[r], ms=4, alpha=0.7,
                    label=NOMBRE[r])
        axs[0].plot(b["intento"], b["mae_validacion"].cummin(), color=COLOR[r], lw=1.5)
        axs[1].scatter(b["lr"], b["mae_validacion"], color=COLOR[r], s=18, alpha=0.7)
        axs[2].scatter(b["ventana"] + (0.6 if r == "gru" else -0.6), b["mae_validacion"],
                       color=COLOR[r], s=18, alpha=0.7)
    axs[0].set_xlabel("Intento (TPE)")
    axs[0].set_ylabel("MAE de validación (pasajeros)")
    axs[0].set_title("Cada configuración y la mejor hasta ese intento", fontsize=9)
    axs[0].legend()
    axs[1].set_xscale("log")
    axs[1].set_xlabel("Tasa de aprendizaje")
    axs[1].set_title("MAE de validación frente a la tasa de aprendizaje", fontsize=9)
    axs[2].set_xlabel("Longitud de la ventana (días)")
    axs[2].set_xticks([7, 14, 21, 28])
    axs[2].set_title("MAE de validación frente a la ventana", fontsize=9)
    guardar(fig, "f11_busqueda_hiperparametros.png",
            "Búsqueda bayesiana de hiperparámetros (30 intentos por red)")


def f12():
    """Métrica principal de cada modelo con su variabilidad entre las 30 semillas."""
    sem = {r: RESULTADOS / "redes" / f"{r}_semillas.csv" for r in pq.REDES}
    sem = {r: pd.read_csv(f) for r, f in sem.items() if f.exists()}
    ag = pd.read_csv(RESULTADOS / "evaluacion" / "metricas_agregadas.csv")
    rng = np.random.default_rng(0)
    fig, axs = plt.subplots(1, 2, figsize=(11, 4))
    for ax, met in [(axs[0], "MAE"), (axs[1], "cobertura_q90")]:
        bp = ax.boxplot([sem[r][met] for r in sem], positions=range(len(sem)), widths=0.5,
                        patch_artist=True)
        for caja, r in zip(bp["boxes"], sem):
            caja.set(facecolor=COLOR[r], alpha=0.4)
        for i, r in enumerate(sem):
            ax.scatter(i + rng.uniform(-0.12, 0.12, len(sem[r])), sem[r][met], s=8,
                       color=COLOR[r], zorder=3)
        etiquetas = [f"{NOMBRE[r]}\n(30 semillas)" for r in sem]
        for m in ["ingenuo", "sarima"]:
            v = ag[(ag["modelo"] == m) & (ag["metrica"] == met)]["media"]
            if len(v):
                ax.scatter([len(etiquetas)], v, marker="D", s=40, color=COLOR[m], zorder=3)
                etiquetas.append(f"{NOMBRE[m]}\n(determinista)")
        ax.set_xticks(range(len(etiquetas)), etiquetas, fontsize=8)
    axs[0].set_title("MAE de prueba (pasajeros por ruta y día)", fontsize=10)
    axs[1].axhline(0.9, color=TINTA2, ls="--", lw=1)
    axs[1].set_title("Cobertura del q90 en prueba (margen original; nominal 0,90)", fontsize=10)
    guardar(fig, "f12_comparacion_semillas.png",
            "Comparación de modelos en prueba (jul–dic 2023): variabilidad entre semillas")


def f13():
    """Cobertura del q90 por tipo de día, antes y después de la recalibración."""
    f = RESULTADOS / "evaluacion" / "cobertura_por_tipo.csv"
    if not f.exists():
        return
    c = pd.read_csv(f)
    tipos = ["normal", "festivo_puente", "fin_anio", "dia_bajo", "todos"]
    nombres = {"normal": "Normal", "festivo_puente": "Festivo / puente",
               "fin_anio": "Fin de año", "dia_bajo": "25 dic / 1 ene", "todos": "Todos"}
    modelos_ = [m for m in ["ingenuo", "sarima", "mlp", "gru"] if m in set(c["modelo"])]
    fig, axs = plt.subplots(1, 2, figsize=(12, 4), sharey=True)
    for ax, var, tit in [(axs[0], "original", "Margen original (calibrado en ene–jun 2023)"),
                         (axs[1], "multiplicativo", "Recalibrado por tipo de día")]:
        ancho = 0.8 / len(modelos_)
        for i, m in enumerate(modelos_):
            g = c[(c["modelo"] == m) & (c["q90"] == var)].set_index("tipo").reindex(tipos)
            ax.bar(np.arange(len(tipos)) + (i - (len(modelos_) - 1) / 2) * ancho,
                   g["cobertura_q90"], ancho, color=COLOR[m], label=NOMBRE[m])
        ax.axhline(0.9, color=TINTA, ls="--", lw=1)
        ax.set_xticks(range(len(tipos)), [nombres[t] for t in tipos], fontsize=8)
        ax.set_ylim(0.5, 1.0)
        ax.set_title(tit, fontsize=10)
    axs[0].set_ylabel("Cobertura del q90 en prueba")
    axs[0].legend(loc="lower left", fontsize=8)
    guardar(fig, "f13_cobertura_recalibracion.png",
            "Cobertura del cuantil 90 por tipo de día (nominal 0,90, línea punteada)")


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    pq.RECALIBRAR = bool(flota.cargar_operacion()["analisis"].get("recalibrar_temporada", True))
    FIG.mkdir(parents=True, exist_ok=True)
    res = json.loads((NEG / "resumen.json").read_text(encoding="utf-8"))
    base = leer_base()
    nom = nombres()
    f1(base, nom)
    f2(base, nom)
    f3(base, nom, res["red"], res["ref"])
    f4()
    f5(res)
    f6(res)
    f7(res)
    f8(res)
    f9()
    f10()
    f11()
    f12()
    f13()


if __name__ == "__main__":
    main()
