"""Modelo final desplegable de cada red: se entrena una vez y se guarda en disco.

Uso:  python final.py mlp      python final.py gru
      --rapido                  (prueba: 2 épocas)

No repite la búsqueda ni las semillas: toma la mejor configuración ya encontrada
(resultados/redes/<familia>_mejor.json) y la semilla de la búsqueda.
  A) Entrena con 2021-2022 y parada temprana en validación (igual que la búsqueda). De ahí
     salen la época de parada, la curva de aprendizaje y los márgenes de error por ruta y
     semana del horizonte (cuantiles 0.50 ... 0.99), como en semillas.py.
  B) Reajusta con TODOS los datos (2021 - dic 2023, escalador recalculado) durante esa misma
     cantidad de épocas y guarda los pesos. Es el modelo que usa la aplicación.
Las métricas que se reportan siguen siendo las de las 30 semillas (semillas.py); este
modelo es una corrida más de la misma configuración, entrenada con todos los datos.

Salida: resultados/redes/<familia>_modelo.pt               (pesos + todo lo necesario para pronosticar)
        resultados/redes/<familia>_final_margenes.csv      (margen por ruta, k y cuantil)
        resultados/redes/<familia>_curva.csv               (pérdida por época, fase A)
        resultados/redes/<familia>_pronostico_final.csv    (t = 2023-12-31, días 1..30, con q90)

Para usarlo desde otro script:
    import final
    paquete = final.cargar_modelo("gru")
    tabla = final.pronosticar(paquete)                 # desde el último día de datos
    tabla = final.pronosticar(paquete, "2023-11-30")   # desde otro origen
"""
import json
import sys
import time
from pathlib import Path

import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import modelos  # noqa: E402
import preparacion as prep  # noqa: E402
import configuracion  # noqa: E402
from busqueda import SALIDA, evaluar, paso_origenes, parametros_entrenamiento  # noqa: E402
from comun import CUANTIL, FIN_PRUEBA, HORIZONTE  # noqa: E402
from semillas import aplicar_margen, margenes  # noqa: E402

FIN_DATOS = FIN_PRUEBA   # último día de la base


def ruta_modelo(familia):
    return SALIDA / f"{familia}_modelo.pt"


def entrenar_final(familia, conf, rapido=False):
    if rapido:
        conf["redes"]["epocas_max"] = 2
    mejor = json.loads((SALIDA / f"{familia}_mejor.json").read_text())
    cfg, semilla = mejor["config"], conf["busqueda"]["semilla"]
    paso = paso_origenes(conf)
    datos = prep.cargar()
    inicio = time.perf_counter()

    # A) parada temprana en validación: época, curva y márgenes
    mae, epoca, _, red_a, tabla_val = evaluar(familia, cfg, datos, semilla, paso,
                                              parametros_entrenamiento(conf))
    curva = pd.DataFrame(red_a.historial).assign(
        parada=lambda d: (d["epoca"] == epoca).astype(int))
    marg = margenes(tabla_val, sorted(set(configuracion.cuantiles(conf)) | {CUANTIL}))
    print(f"[{familia}] fase A: época {epoca} | MAE validación {mae:.2f} "
          f"({time.perf_counter() - inicio:.0f} s)", flush=True)

    # B) reajuste con todos los datos durante 'epoca' épocas
    esc = prep.escalador(datos, FIN_DATOS)
    ent = prep.ventanas(datos, prep.origenes_entrenamiento(datos, FIN_DATOS, paso),
                        cfg["ventana"], esc, FIN_DATOS)
    modelos.fijar_semilla(semilla)
    red = modelos.construir(familia, cfg, len(datos["rutas"]), ent, HORIZONTE)
    red, _ = modelos.entrenar(red, cfg, ent, epocas=max(epoca, 1), semilla=semilla)

    paquete = {
        "familia": familia, "config": cfg, "epocas": int(max(epoca, 1)), "semilla": semilla,
        "paso_origenes": int(paso), "fin_datos": str(FIN_DATOS.date()),
        "rutas": [list(r) for r in datos["rutas"]],
        "media": torch.tensor(esc[0]), "desv": torch.tensor(esc[1]),
        "forma": {"n_pasado": int(ent["pasado"].shape[2]),
                  "n_futuro": int(ent["futuro"].shape[1])},
        "pesos": {k: v.detach().cpu() for k, v in red.state_dict().items()},
    }
    SALIDA.mkdir(parents=True, exist_ok=True)
    torch.save(paquete, ruta_modelo(familia))
    marg.to_csv(SALIDA / f"{familia}_final_margenes.csv", index=False)
    curva.to_csv(SALIDA / f"{familia}_curva.csv", index=False)

    paquete = cargar_modelo(familia)          # se verifica que se pueda leer de vuelta
    pronosticar(paquete, datos=datos).to_csv(SALIDA / f"{familia}_pronostico_final.csv",
                                             index=False)
    print(f"[{familia}] modelo guardado en {ruta_modelo(familia)} "
          f"({time.perf_counter() - inicio:.0f} s en total)")


def cargar_modelo(familia):
    """Lee el .pt y reconstruye la red lista para pronosticar (en el dispositivo disponible)."""
    archivo = ruta_modelo(familia)
    if not archivo.exists():
        raise FileNotFoundError(f"No existe {archivo}. Córralo con: "
                                f"python main.py --modo completo --pasos final")
    p = torch.load(archivo, map_location="cpu", weights_only=True)
    cfg, forma = p["config"], p["forma"]
    red = modelos.ARQUITECTURAS[p["familia"]](
        len(p["rutas"]), cfg["ventana"], forma["n_pasado"], forma["n_futuro"], HORIZONTE,
        cfg["capas"], cfg["unidades"], cfg["dropout"], cfg["emb"])
    red.load_state_dict(p["pesos"])
    red.to(modelos.DISPOSITIVO).eval()
    p["red"] = red
    p["margenes"] = pd.read_csv(SALIDA / f"{p['familia']}_final_margenes.csv",
                                dtype={"origen": str, "destino": str})
    return p


def pronosticar(paquete, origen=None, cuantil=CUANTIL, datos=None):
    """Pronóstico de t+1..t+30 para todas las rutas desde el día 'origen' (por defecto, el
    último día de datos). Columna q90 = pronóstico + margen del cuantil pedido."""
    datos = datos or prep.cargar()
    if [list(r) for r in datos["rutas"]] != paquete["rutas"]:
        raise SystemExit("Las rutas de la base no coinciden con las del modelo guardado")
    origen = pd.Timestamp(origen or paquete["fin_datos"])
    t = prep.indice(datos, origen)
    if not paquete["config"]["ventana"] - 1 <= t <= prep.indice(datos, paquete["fin_datos"]):
        raise ValueError(f"Origen {origen.date()} fuera del rango de datos")
    esc = (paquete["media"].numpy(), paquete["desv"].numpy())
    fin = origen + pd.Timedelta(days=HORIZONTE)
    m = prep.ventanas(datos, [t], paquete["config"]["ventana"], esc, fin)
    tabla = prep.a_tabla(datos, m, modelos.predecir(paquete["red"], m), esc, fin)
    return aplicar_margen(tabla, paquete["margenes"], cuantil)


if __name__ == "__main__":
    arg = configuracion.argumentos()
    arg.add_argument("familia", choices=list(modelos.ARQUITECTURAS))
    arg.add_argument("--rapido", action="store_true", help="prueba: 2 épocas")
    a = arg.parse_args()
    entrenar_final(a.familia, configuracion.cargar(a.set, a.config), a.rapido)
