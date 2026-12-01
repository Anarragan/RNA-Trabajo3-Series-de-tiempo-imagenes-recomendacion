"""Curva de aprendizaje y arquitectura de la red final (insumo de las figuras).

Uso:  python curvas.py mlp      python curvas.py gru
      python curvas.py gru --solo-arquitectura   (sin entrenar, segundos)

Repite un solo entrenamiento de la mejor configuración (resultados/redes/<familia>_mejor.json)
exactamente como la búsqueda: 2021-2022, parada temprana con la validación, semilla de la
búsqueda. Una sola corrida: no cambia ningún resultado ni el presupuesto.

Salida: resultados/redes/<familia>_curva.csv         (pérdida por época; columna parada = 1
                                                       en la época que se conservó)
        resultados/redes/<familia>_arquitectura.csv  (capas, forma de salida, parámetros)
"""
import json
import sys
from pathlib import Path

import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import modelos  # noqa: E402
import preparacion as prep  # noqa: E402
import configuracion  # noqa: E402
from busqueda import SALIDA, evaluar, parametros_entrenamiento  # noqa: E402
from comun import FIN_ENTRENAMIENTO, ORIGENES_VALIDACION  # noqa: E402


def arquitectura(red, muestra):
    """Una fila por módulo hoja: tipo, forma de salida para un lote de 1 y parámetros."""
    filas, ganchos = [], []

    def anotar(nombre):
        def gancho(mod, _, salida):
            salida = salida[0] if isinstance(salida, tuple) else salida
            filas.append({"capa": nombre, "tipo": type(mod).__name__,
                          "salida": list(salida.shape),
                          "parametros": sum(p.numel() for p in mod.parameters()
                                            if p.requires_grad)})
        return gancho

    for nombre, mod in red.named_modules():
        if nombre and not list(mod.children()):
            ganchos.append(mod.register_forward_hook(anotar(nombre)))
    red.eval()
    with torch.no_grad():
        red(*(t[:1] for t in muestra[:3]))
    for g in ganchos:
        g.remove()
    return pd.DataFrame(filas)


def main(familia, conf, solo_arquitectura=False):
    """solo_arquitectura: construye la red con la mejor configuración y guarda la tabla de
    capas sin entrenar (segundos; la arquitectura no depende de los pesos)."""
    mejor = json.loads((SALIDA / f"{familia}_mejor.json").read_text())
    datos = prep.cargar()
    esc = prep.escalador(datos, FIN_ENTRENAMIENTO)
    val = prep.ventanas(datos, [prep.indice(datos, ORIGENES_VALIDACION[0])],
                        mejor["config"]["ventana"], esc, FIN_ENTRENAMIENTO)
    if solo_arquitectura:
        red = modelos.construir(familia, mejor["config"], len(datos["rutas"]), val,
                                val["objetivo"].shape[1])
        mae, epoca, n_par = mejor["mae_validacion"], mejor["epoca"],             modelos.parametros_entrenables(red)
    else:
        mae, epoca, n_par, red, _ = evaluar(familia, mejor["config"], datos,
                                            conf["busqueda"]["semilla"], mejor["paso_origenes"],
                                            parametros_entrenamiento(conf))
        curva = pd.DataFrame(red.historial).assign(
            parada=lambda d: (d["epoca"] == epoca).astype(int))
        curva.to_csv(SALIDA / f"{familia}_curva.csv", index=False)
    arq = arquitectura(red, modelos._a_dispositivo(val))
    entradas = pd.DataFrame([{"capa": f"entrada_{k}", "tipo": "Entrada",
                              "salida": [1, *val[k].shape[1:]], "parametros": 0}
                             for k in ("pasado", "futuro", "ruta")])
    pd.concat([entradas, arq]).to_csv(SALIDA / f"{familia}_arquitectura.csv", index=False)
    print(f"[{familia}] época conservada {epoca} | MAE val {mae:.2f} | {n_par} parámetros")


if __name__ == "__main__":
    arg = configuracion.argumentos()
    arg.add_argument("familia", choices=["mlp", "gru"])
    arg.add_argument("--solo-arquitectura", action="store_true",
                     help="solo la tabla de capas, sin entrenar")
    a = arg.parse_args()
    main(a.familia, configuracion.cargar(a.set, a.config), a.solo_arquitectura)
