"""Dimensionamiento de flota y conductores (preguntas de negocio del Módulo 1).

Todos los parámetros vienen de config/operacion.yaml. Los que la configuración marca como
EMPIRICO se calculan aquí SOLO con los datos de entrenamiento (2021-2022), por ruta:
  clase de vehículo  la que más pasajeros movió en la ruta  -> capacidad (operacion.yaml)
  distancia          entre cabeceras municipales (coordenadas DIVIPOLA, fórmula de haversine)
  horas de operación percentiles 2.5 % y 97.5 % de HORA_DESPACHO (ponderados por despachos)
Se guardan en resultados/negocio/parametros_ruta.csv (se recalculan con --recalcular).

Fórmulas (ruta r, día d; D = demanda planeada, pronóstico puntual o cuantil alto):
  despachos(r,d)  = ceil( D(r,d) / (capacidad_r * ocupacion_objetivo) )
  t_viaje_r       = distancia_r * factor_tortuosidad / velocidad_media          (h, un sentido)
  ciclo_r         = 2 * (t_viaje_r + tiempo_terminal)                       (ida y vuelta, h)
  ventana_r       = hora_fin_r + 1 - hora_inicio_r   (horario de despacho observado, h)
  vueltas_r       = ciclos completos dentro del horario observado: floor(ventana_r / ciclo_r);
                    si el ciclo no cabe en el horario, el vehículo tarda
                    ceil(ciclo_r / ventana_r) días por vuelta (vueltas = 1 / esos días)
  vehiculos(r,d)  = ceil( despachos(r,d) / vueltas_r )
Un vehículo que sale en la ruta A->B regresa por B->A, así que cada par de rutas (ida y
regreso) comparte flota: vehiculos_par(d) = ceil( max(despachos A->B, despachos B->A) / vueltas ).
La flota de los 30 días = suma por par del máximo diario (un vehículo no cambia de par).

Conductores (por par y día):
  horas(d)        = max(despachos de los dos sentidos) * ciclo * (2 si t_viaje > 8 h, si no 1)
  horas_turno     = min(jornada_diaria, jornada_semanal_vigente / dias_trabajo_semana)
  en_servicio(d)  = ceil( horas(d) / horas_turno )
  plantilla       = ceil( max_d en_servicio(d) * 7 / dias_trabajo_semana / (1 - ausentismo) )
"""
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

SRC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC))
from comun import BASE, FIN_ENTRENAMIENTO, RESULTADOS, RUTA, leer_base  # noqa: E402

OPERACION = BASE / "config" / "operacion.yaml"
SALIDA = RESULTADOS / "negocio"
PARAMETROS = SALIDA / "parametros_ruta.csv"
# parámetros que se pueden mover en la sensibilidad (multiplican el valor de la configuración)
FACTORES = ["capacidad", "ocupacion", "velocidad", "tortuosidad", "tiempo_terminal", "horas"]


def cargar_operacion(archivo=OPERACION):
    with open(archivo, encoding="utf-8") as f:
        return yaml.safe_load(f)


# ---------------------------------------------------------------- parámetros empíricos
def _percentil_ponderado(g, p):
    g = g.sort_values("hora")
    acum = (g["despachos"].cumsum() / g["despachos"].sum()).to_numpy()
    return int(g["hora"].iloc[min(np.searchsorted(acum, p), len(g) - 1)])


def _haversine(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 2 * 6371.0 * np.arcsin(np.sqrt(a))


def parametros_empiricos(op, recalcular=False):
    """Clase, distancia y horas de operación por ruta, solo con 2021-2022."""
    if PARAMETROS.exists() and not recalcular:
        return pd.read_csv(PARAMETROS, dtype={"origen": str, "destino": str})
    rutas = leer_base()[RUTA].drop_duplicates()
    claves = set(rutas.itertuples(index=False, name=None))
    partes = []
    for f in sorted((BASE / "data" / "mensual").glob("*.csv.gz")):
        if pd.Timestamp(f.name[:7] + "-01") > FIN_ENTRENAMIENTO:
            continue
        d = pd.read_csv(f, dtype=str, usecols=["CLASE_VEHICULO", "MUNICIPIO_ORIGEN_RUTA",
                                               "MUNICIPIO_DESTINO_RUTA", "HORA_DESPACHO",
                                               "TIPO_DESPACHO", "DESPACHOS", "PASAJEROS"])
        d = d[d["TIPO_DESPACHO"] == "ORIGEN"]
        d = pd.DataFrame({"origen": d["MUNICIPIO_ORIGEN_RUTA"].str.zfill(5),
                          "destino": d["MUNICIPIO_DESTINO_RUTA"].str.zfill(5),
                          "clase": d["CLASE_VEHICULO"],
                          "hora": pd.to_numeric(d["HORA_DESPACHO"], errors="coerce"),
                          "despachos": pd.to_numeric(d["DESPACHOS"], errors="coerce"),
                          "pasajeros": pd.to_numeric(d["PASAJEROS"], errors="coerce")}).dropna()
        d = d[[k in claves for k in zip(d["origen"], d["destino"])]]
        partes.append(d.groupby(RUTA + ["clase", "hora"], as_index=False)[
            ["despachos", "pasajeros"]].sum())
        print(f"  leído {f.name}", flush=True)
    m = pd.concat(partes).groupby(RUTA + ["clase", "hora"], as_index=False).sum()

    por_clase = m.groupby(RUTA + ["clase"], as_index=False)[["despachos", "pasajeros"]].sum()
    clase = por_clase.loc[por_clase.groupby(RUTA)["pasajeros"].idxmax(), RUTA + ["clase"]]
    tot = por_clase.groupby(RUTA)[["despachos", "pasajeros"]].sum()
    por_hora = m.groupby(RUTA + ["hora"], as_index=False)["despachos"].sum()
    h = op["horas_operacion"]
    horas = por_hora.groupby(RUTA).apply(lambda g: pd.Series({
        "hora_inicio": _percentil_ponderado(g, h["percentil_inicio"]),
        "hora_fin": _percentil_ponderado(g, h["percentil_fin"])}), include_groups=False)

    geo = pd.read_csv(BASE / "data" / "externos" / "divipola_dane.csv", dtype=str)
    geo = geo.assign(lat=geo["latitud"].str.replace(",", ".").astype(float),
                     lon=geo["longitud"].str.replace(",", ".").astype(float),
                     nombre=geo["nom_mpio"].str.title()).set_index("cod_mpio")
    p = clase.merge(tot.reset_index(), on=RUTA).merge(horas.reset_index(), on=RUTA)
    p["pasajeros_por_despacho"] = p["pasajeros"] / p["despachos"]
    for lado in RUTA:
        p = p.join(geo[["lat", "lon", "nombre"]].add_prefix(f"{lado}_"), on=lado)
    p["distancia_km"] = _haversine(p["origen_lat"], p["origen_lon"],
                                   p["destino_lat"], p["destino_lon"])
    p = p.rename(columns={"origen_nombre": "nombre_origen", "destino_nombre": "nombre_destino"})
    p = p[RUTA + ["nombre_origen", "nombre_destino", "clase", "pasajeros_por_despacho",
                  "distancia_km", "hora_inicio", "hora_fin"]]
    faltan = len(rutas) - len(p)
    if faltan:
        raise SystemExit(f"{faltan} rutas sin parámetros empíricos")
    SALIDA.mkdir(parents=True, exist_ok=True)
    p.to_csv(PARAMETROS, index=False)
    return p


def parametros(op, emp, factores=None):
    """Parámetros operativos por ruta. 'factores' multiplica los de FACTORES (sensibilidad)."""
    f = {k: 1.0 for k in FACTORES} | (factores or {})
    c = op["ciclo"]
    p = emp.copy()
    p["capacidad"] = p["clase"].map(op["capacidad_por_clase"]) * f["capacidad"]
    if p["capacidad"].isna().any():
        raise SystemExit("Hay clases de vehículo sin capacidad en operacion.yaml")
    p["ocupacion"] = min(op["ocupacion_objetivo"] * f["ocupacion"], 1.0)
    p["cupo"] = p["capacidad"] * p["ocupacion"]
    p["t_viaje_h"] = (p["distancia_km"] * c["factor_tortuosidad"] * f["tortuosidad"]
                      / (c["velocidad_media_kmh"] * f["velocidad"]))
    p["ciclo_h"] = 2 * (p["t_viaje_h"] + c["tiempo_terminal_h"] * f["tiempo_terminal"])
    p["ventana_h"] = np.minimum((p["hora_fin"] + 1 - p["hora_inicio"]) * f["horas"], 24)
    p["vueltas"] = np.where(p["ciclo_h"] > p["ventana_h"],
                            1 / np.ceil(p["ciclo_h"] / p["ventana_h"]),
                            np.floor(p["ventana_h"] / p["ciclo_h"]))
    p["segundo_conductor"] = (p["t_viaje_h"] >
                              op["conductores"]["horas_trayecto_segundo_conductor"]).astype(int)
    p["par"] = [f"{min(a, b)}-{max(a, b)}" for a, b in zip(p["origen"], p["destino"])]
    return p


def horas_turno(op, fechas):
    """Horas que un conductor puede trabajar por día según la norma vigente en cada fecha."""
    c = op["conductores"]
    vigencias = sorted((pd.Timestamp(k), v) for k, v in c["jornada_semanal_max_h"].items())

    def semanal(fecha):
        return [v for desde, v in vigencias if desde <= fecha][-1]
    return pd.Series({d: min(c["jornada_diaria_h"], semanal(d) / c["dias_trabajo_semana"])
                      for d in pd.DatetimeIndex(fechas).unique()})


# ---------------------------------------------------------------- dimensionamiento
def dimensionar(demanda, prm, op):
    """demanda: columnas origen, destino, fecha, demanda (pasajeros planeados).
    Devuelve (por ruta y día, por par y día, sistema por día)."""
    r = demanda[RUTA + ["fecha", "demanda"]].merge(prm, on=RUTA, how="left")
    d = np.maximum(r["demanda"].fillna(0).to_numpy(), 0)
    r["despachos"] = np.ceil(d / r["cupo"] - 1e-9)
    r["vehiculos"] = np.ceil(r["despachos"] / r["vueltas"] - 1e-9)

    c = op["conductores"]
    pares = r.groupby(["par", "fecha"], as_index=False).agg(
        despachos=("despachos", "max"), vueltas=("vueltas", "min"), ciclo_h=("ciclo_h", "max"),
        segundo=("segundo_conductor", "max"))
    pares["vehiculos"] = np.ceil(pares["despachos"] / pares["vueltas"] - 1e-9)
    pares["horas"] = pares["despachos"] * pares["ciclo_h"] * (1 + pares["segundo"])
    pares["en_servicio"] = np.ceil(pares["horas"] / pares["fecha"].map(horas_turno(op, pares["fecha"])) - 1e-9)

    sistema = pares.groupby("fecha", as_index=False)[["vehiculos", "en_servicio"]].sum()
    sistema = sistema.merge(r.groupby("fecha", as_index=False)[["demanda", "despachos"]].sum(),
                            on="fecha")
    sistema["plantilla"] = np.ceil(sistema["en_servicio"] * 7 / c["dias_trabajo_semana"]
                                   / (1 - c["ausentismo"]))
    return r, pares, sistema


def resumen(pares, op):
    """Flota y plantilla para todo el periodo: por par, el máximo diario (no se comparten)."""
    c = op["conductores"]
    m = pares.groupby("par")[["vehiculos", "en_servicio"]].max()
    plantilla = np.ceil(m["en_servicio"] * 7 / c["dias_trabajo_semana"] / (1 - c["ausentismo"]))
    return {"flota": int(m["vehiculos"].sum()), "conductores": int(plantilla.sum()),
            "despachos_dia": float(pares.groupby("fecha")["despachos"].sum().mean()),
            "vehiculos_dia_max": int(pares.groupby("fecha")["vehiculos"].sum().max())}
