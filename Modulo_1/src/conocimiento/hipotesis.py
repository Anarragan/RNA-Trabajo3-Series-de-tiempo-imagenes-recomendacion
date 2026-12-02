"""Prueba de las hipótesis H1-H6 sobre los determinantes de la demanda (README, tarea 3).

Uso (desde src/conocimiento):  python hipotesis.py

Datos: data/base_demanda.csv, solo entrenamiento + validación (2021-01-01 a 2023-06-30) y
solo días observados (faltante = 0). La prueba (jul-dic 2023) no se mira.

Comparación. Para un día marcado d se toma como referencia la mediana de los MISMOS días de
la semana de semanas normales cercanas (d ± 7, 14, 21, 28 días) que no tengan ninguna
bandera de calendario ni restricciones COVID. Efecto del día = y(d) / referencia. Por ruta y
año se resume con la mediana de los efectos.

Criterio (el del README):
  H1-H5: se confirma en una ruta si el efecto mediano sube al menos 10 % (o cae al menos
         10 % en navidad y anio_nuevo) en CADA año disponible; parcial si se cumple en el
         conjunto pero no en todos los años; si no, se rechaza.
  H1:    viernes y domingo frente a martes y miércoles de semanas normales:
         min(mediana viernes, mediana domingo) / max(mediana martes, mediana miércoles).
  H2:    puente_salida y puente_retorno (las dos deben subir); festivo aislado ≈ domingo se
         reporta aparte (cociente festivo aislado / domingo normal cercano).
  H3:    receso_escolar (sin fin de año).
  H4:    miércoles santo, jueves santo y domingo de Pascua (los tres juntos).
  H5:    temporada_fin_anio sube; navidad y anio_nuevo caen.
  H6:    días con restricciones_covid = 1 al menos 10 % por debajo del mismo mes de 2022;
         crecimiento 2022 vs. 2021 >= 10 %; |ene-jun 2023 vs. ene-jun 2022| < 10 %.

Salida en resultados/descriptivo/: hipotesis_por_ruta.csv, hipotesis_resumen.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from comun import FIN_VALIDACION, RESULTADOS, RUTA, leer_base  # noqa: E402

SALIDA = RESULTADOS / "descriptivo"
BANDERAS = ["festivo", "puente", "puente_salida", "puente_retorno", "receso_escolar",
            "miercoles_santo", "jueves_santo", "domingo_pascua", "temporada_fin_anio",
            "navidad", "anio_nuevo", "restricciones_covid"]
UMBRAL = 0.10
DESFASES = [-28, -21, -14, -7, 7, 14, 21, 28]


def preparar():
    b = leer_base()
    b = b[b["fecha"] <= FIN_VALIDACION]
    y = b.assign(ruta=b["origen"] + "-" + b["destino"]).pivot(index="fecha", columns="ruta",
                                                             values="pasajeros")
    obs = b.assign(ruta=b["origen"] + "-" + b["destino"]).pivot(index="fecha", columns="ruta",
                                                               values="faltante") == 0
    y = y.where(obs)
    cal = b.groupby("fecha")[BANDERAS + ["dia_semana"]].max().reindex(y.index)
    cal["normal"] = cal[BANDERAS].sum(axis=1) == 0
    return y, cal


def efectos(y, cal, mascara):
    """Efecto y(d)/referencia para cada fecha marcada (filas) y ruta (columnas)."""
    normales = set(cal.index[cal["normal"]])
    filas = {}
    for d in cal.index[mascara]:
        ref = [d + pd.Timedelta(days=k) for k in DESFASES]
        ref = [r for r in ref if r in normales]
        if len(ref) < 2:
            continue
        filas[d] = y.loc[d] / y.loc[ref].median()
    return pd.DataFrame(filas).T


def por_anio(ef):
    """Mediana del efecto por año y ruta, y en todo el periodo."""
    if ef.empty:
        return pd.DataFrame()
    r = ef.groupby(ef.index.year).median()
    r.loc["total"] = ef.median()
    return r


def estado(r, sube=True):
    """Confirmada / parcial / rechazada por ruta, a partir de la tabla año x ruta."""
    ok = (r >= 1 + UMBRAL) if sube else (r <= 1 - UMBRAL)
    anios = ok.drop(index="total")
    disponible = r.drop(index="total").notna()
    todos = (anios | ~disponible).all() & disponible.any()
    return pd.Series(np.where(todos & ok.loc["total"], "confirmada",
                              np.where(ok.loc["total"] | anios.any(), "parcial", "rechazada")),
                     index=r.columns)


def combinar(*estados):
    """Varios criterios que deben cumplirse a la vez (p. ej. salida y retorno)."""
    e = pd.concat(estados, axis=1)
    return pd.Series(np.where((e == "confirmada").all(axis=1), "confirmada",
                              np.where((e == "rechazada").all(axis=1), "rechazada", "parcial")),
                     index=e.index)


def h1(y, cal):
    n = y[cal["normal"]]
    dia = cal.loc[cal["normal"], "dia_semana"]
    res = {}
    for anio, g in n.groupby(n.index.year):
        m = g.groupby(dia[g.index]).median()
        res[anio] = m.loc[[5, 7]].min() / m.loc[[2, 3]].max()
    m = n.groupby(dia).median()
    res["total"] = m.loc[[5, 7]].min() / m.loc[[2, 3]].max()
    return pd.DataFrame(res).T


def h6(y, cal):
    mes = y.index.to_period("M")
    mensual = y.groupby(mes).mean()
    covid = cal["restricciones_covid"] == 1
    meses_covid = sorted(set(mes[covid]))
    a = mensual.loc[meses_covid].mean()
    b = mensual.loc[[m + 12 for m in meses_covid if m + 12 in mensual.index]].mean()
    caida = a / b
    anual = y.groupby(y.index.year).mean()
    crec22 = anual.loc[2022] / anual.loc[2021]
    s1 = y[y.index.month <= 6]
    s1 = s1.groupby(s1.index.year).mean()
    crec23 = s1.loc[2023] / s1.loc[2022]
    ok = pd.DataFrame({"covid": caida <= 1 - UMBRAL, "crec22": crec22 >= 1 + UMBRAL,
                       "estable23": (crec23 - 1).abs() < UMBRAL})
    est = np.where(ok.all(axis=1), "confirmada",
                   np.where(ok.any(axis=1), "parcial", "rechazada"))
    tabla = pd.DataFrame({"covid_vs_2022": caida, "crecimiento_2022": crec22,
                          "crecimiento_s1_2023": crec23})
    return pd.Series(est, index=y.columns), tabla


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    y, cal = preparar()
    filas, detalle = {}, []

    r1 = h1(y, cal)
    filas["H1 día de la semana"] = estado(r1)
    detalle.append(r1.loc[["total"]].assign(hipotesis="H1 (vie,dom)/(mar,mié)"))

    for nombre, col, sube in [("H2 puente_salida", "puente_salida", True),
                              ("H2 puente_retorno", "puente_retorno", True),
                              ("H3 receso_escolar", "receso_escolar", True),
                              ("H4 miercoles_santo", "miercoles_santo", True),
                              ("H4 jueves_santo", "jueves_santo", True),
                              ("H4 domingo_pascua", "domingo_pascua", True),
                              ("H5 temporada_fin_anio", "temporada_fin_anio", True),
                              ("H5 navidad", "navidad", False),
                              ("H5 anio_nuevo", "anio_nuevo", False)]:
        mascara = cal[col] == 1
        if col == "receso_escolar":
            mascara &= cal["temporada_fin_anio"] == 0
        r = por_anio(efectos(y, cal, mascara.to_numpy()))
        filas[nombre] = estado(r, sube)
        detalle.append(r.loc[["total"]].assign(hipotesis=nombre))

    # Festivo aislado (no puente) frente a domingos normales cercanos: ¿se parece a domingo?
    aislado = (cal["festivo"] == 1) & (cal["puente"] == 0) & (cal["dia_semana"] < 6)
    dom = cal["normal"] & (cal["dia_semana"] == 7)
    cocientes = []
    for d in cal.index[aislado]:
        ref = [d + pd.Timedelta(days=k) for k in range(-10, 11) if d + pd.Timedelta(days=k) in dom.index
               and dom.get(d + pd.Timedelta(days=k), False)]
        if ref:
            cocientes.append(y.loc[d] / y.loc[ref].median())
    festivo_domingo = pd.DataFrame(cocientes).median() if cocientes else pd.Series(dtype=float)

    filas["H2 puentes (salida y retorno)"] = combinar(filas["H2 puente_salida"],
                                                      filas["H2 puente_retorno"])
    filas["H4 Semana Santa (los tres días)"] = combinar(filas["H4 miercoles_santo"],
                                                        filas["H4 jueves_santo"],
                                                        filas["H4 domingo_pascua"])
    filas["H5 fin de año (sube y caen 25 y 1)"] = combinar(filas["H5 temporada_fin_anio"],
                                                           filas["H5 navidad"],
                                                           filas["H5 anio_nuevo"])
    e6, t6 = h6(y, cal)
    filas["H6 pospandemia"] = e6

    por_ruta = pd.DataFrame(filas)
    SALIDA.mkdir(parents=True, exist_ok=True)
    por_ruta.rename_axis("ruta").to_csv(SALIDA / "hipotesis_por_ruta.csv")
    efectos_tot = pd.concat(detalle).set_index("hipotesis")
    resumen = por_ruta.apply(lambda s: s.value_counts()).T.fillna(0).astype(int)
    resumen = resumen.reindex(columns=["confirmada", "parcial", "rechazada"], fill_value=0)
    med = efectos_tot.drop(columns="hipotesis", errors="ignore").median(axis=1)
    resumen["efecto_mediano_rutas"] = med.reindex(resumen.index.str.replace(
        "H1 día de la semana", "H1 (vie,dom)/(mar,mié)")).to_numpy()
    resumen["rutas"] = len(por_ruta)
    resumen["veredicto"] = np.select(
        [resumen["confirmada"] >= 0.5 * len(por_ruta),
         resumen["confirmada"] + resumen["parcial"] >= 0.5 * len(por_ruta)],
        ["confirmada", "parcial"], "rechazada")
    resumen.rename_axis("hipotesis").to_csv(SALIDA / "hipotesis_resumen.csv")
    t6.describe().to_csv(SALIDA / "hipotesis_h6_detalle.csv")
    print(resumen.to_string())
    if not festivo_domingo.empty:
        print(f"\nFestivo aislado / domingo normal cercano (mediana de rutas): "
              f"{festivo_domingo.median():.2f}")
    print("\nH6 (mediana de rutas):", t6.median().round(3).to_dict())


if __name__ == "__main__":
    main()
