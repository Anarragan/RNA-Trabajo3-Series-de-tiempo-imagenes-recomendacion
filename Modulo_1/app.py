"""Aplicación del Módulo 1 para el planeador.

Se abre con un solo comando (desde Modulo_1):   python main.py --modo app

Elige una ruta y ve:
  - el pronóstico de los próximos 30 días con su banda de incertidumbre,
  - los despachos, vehículos y conductores requeridos,
  - cómo cambian al mover la ocupación objetivo y el cuantil con el que se planea.
Usa siempre el mejor modelo (menor MAE de prueba entre las redes con modelo final guardado).
Las fórmulas de flota y conductores están en src/negocio/flota.py y los demás parámetros
operativos en config/operacion.yaml.
"""
import copy
import math
import sys
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

RAIZ = Path(__file__).resolve().parent
for p in ["src", "src/redes", "src/negocio"]:
    sys.path.insert(0, str(RAIZ / p))
import final  # noqa: E402
import flota  # noqa: E402
import preparacion as prep  # noqa: E402
from comun import RESULTADOS, RUTA  # noqa: E402

AZUL, NARANJA = "#2a78d6", "#eb6834"
st.set_page_config(page_title="Pronóstico y flota", layout="wide")


@st.cache_resource
def cargar():
    m = pd.read_csv(RESULTADOS / "evaluacion" / "metricas_agregadas.csv")
    mae = m[m["metrica"] == "MAE"].set_index("modelo")["media"]
    redes = [r for r in mae.sort_values().index
             if r in ("mlp", "gru") and final.ruta_modelo(r).exists()]
    if not redes:
        return None
    paquete, datos = final.cargar_modelo(redes[0]), prep.cargar()
    op = flota.cargar_operacion()
    emp = flota.parametros_empiricos(op)
    nombres = emp.set_index(RUTA)[["nombre_origen", "nombre_destino"]]
    return redes[0], paquete, datos, op, emp, nombres


@st.cache_data
def pronostico(cuantil):
    _, paquete, datos, _, _, nombres = cargar()
    t = final.pronosticar(paquete, cuantil=cuantil, datos=datos).rename(columns={"q90": "plan"})
    t = t.join(nombres, on=RUTA)
    t["ruta"] = t["nombre_origen"] + " → " + t["nombre_destino"]
    return t


def dimensionar(t, ocupacion):
    _, _, _, op, emp, _ = cargar()
    op = copy.deepcopy(op)
    op["ocupacion_objetivo"] = ocupacion
    rutas, pares, _ = flota.dimensionar(t.assign(demanda=t["plan"]), flota.parametros(op, emp), op)
    return rutas, pares, flota.resumen(pares, op), op


def plantilla(en_servicio, op):
    c = op["conductores"]
    return math.ceil(en_servicio * 7 / c["dias_trabajo_semana"] / (1 - c["ausentismo"]))


# ---------------------------------------------------------------- interfaz
datos_app = cargar()
if datos_app is None:
    st.error("No hay modelo guardado. Ejecute: python main.py --modo app")
    st.stop()
red, paquete, _, op_base, _, _ = datos_app
inicio = pd.Timestamp(paquete["fin_datos"]) + pd.Timedelta(days=1)
ocup_base = float(op_base["ocupacion_objetivo"])

st.title("Pronóstico de pasajeros y flota para los próximos 30 días")
st.caption(f"Del {inicio:%d/%m/%Y} al {inicio + pd.Timedelta(days=29):%d/%m/%Y} · "
           f"modelo {red.upper()} (el de menor error en la prueba)")

with st.sidebar:
    ruta = st.selectbox("Ruta", sorted(pronostico(0.9)["ruta"].unique()))
    st.divider()
    st.subheader("Supuestos del plan")
    cuantil = st.slider("Cuantil para planear", 0.50, 0.99, 0.90, 0.01,
                        help="0.50: la demanda supera el plan la mitad de los días. "
                             "0.90: solo 1 de cada 10 días la demanda supera el plan.")
    ocupacion = st.slider("Ocupación objetivo", 0.50, 1.00, ocup_base, 0.05,
                          help="Fracción de los puestos de cada vehículo que se planea llenar.")

t = pronostico(round(cuantil, 2))
rutas, pares, total, op = dimensionar(t, ocupacion)
_, _, total_base, _ = dimensionar(pronostico(0.9), ocup_base)

r = t[t["ruta"] == ruta].sort_values("fecha")
rr = rutas.merge(r[RUTA + ["fecha"]], on=RUTA + ["fecha"]).sort_values("fecha")
pp = pares[pares["par"] == rr["par"].iloc[0]].sort_values("fecha")

# 1) pronóstico con banda
st.subheader(f"Pasajeros por día · {ruta}")
banda = alt.Chart(r).mark_area(color=AZUL, opacity=0.18).encode(
    x=alt.X("fecha:T", title=None), y=alt.Y("pronostico:Q", title="Pasajeros"), y2="plan:Q")
linea = alt.Chart(r).mark_line(color=AZUL, strokeWidth=2, point=True).encode(
    x="fecha:T", y="pronostico:Q",
    tooltip=[alt.Tooltip("fecha:T", title="Fecha", format="%d/%m/%Y"),
             alt.Tooltip("pronostico:Q", title="Pronóstico", format=",.0f"),
             alt.Tooltip("plan:Q", title=f"Plan (cuantil {cuantil:.2f})", format=",.0f")])
st.altair_chart((banda + linea).properties(height=300), width="stretch")
st.caption(f"Línea: pronóstico. Banda: hasta el cuantil {cuantil:.2f}, que es la demanda con la "
           "que se calcula la flota.")

# 2) lo que necesita la ruta
st.subheader("Lo que necesita esta ruta")
c = st.columns(3)
c[0].metric("Despachos por día (promedio)", f"{rr['despachos'].mean():,.0f}")
c[1].metric("Vehículos requeridos", f"{int(pp['vehiculos'].max()):,}",
            help="Día de mayor necesidad. Los vehículos de ida regresan por la ruta de vuelta, "
                 "así que el número vale para los dos sentidos.")
c[2].metric("Conductores requeridos", f"{plantilla(pp['en_servicio'].max(), op):,}",
            help="Incluye descanso semanal y ausentismo. Ida y vuelta juntas.")
dias = rr[["fecha", "despachos"]].merge(pp[["fecha", "vehiculos"]], on="fecha").melt(
    "fecha", var_name="serie", value_name="cantidad")
dias["serie"] = dias["serie"].map({"despachos": "Despachos", "vehiculos": "Vehículos"})
st.altair_chart(alt.Chart(dias).mark_line(point=True, strokeWidth=2).encode(
    x=alt.X("fecha:T", title=None), y=alt.Y("cantidad:Q", title=None),
    color=alt.Color("serie:N", scale=alt.Scale(range=[AZUL, NARANJA]),
                    legend=alt.Legend(orient="top", title=None)),
    tooltip=[alt.Tooltip("fecha:T", title="Fecha", format="%d/%m/%Y"), "serie:N", "cantidad:Q"])
    .properties(height=240), width="stretch")

# 3) toda la empresa y el efecto de los supuestos
st.subheader("Toda la empresa")
st.caption(f"Entre paréntesis, el cambio frente al plan de referencia (cuantil 0.90, "
           f"ocupación {ocup_base:.2f}).")
c = st.columns(2)
c[0].metric("Flota requerida", f"{total['flota']:,}",
            f"{total['flota'] - total_base['flota']:+,}", delta_color="off")
c[1].metric("Conductores requeridos", f"{total['conductores']:,}",
            f"{total['conductores'] - total_base['conductores']:+,}", delta_color="off")
