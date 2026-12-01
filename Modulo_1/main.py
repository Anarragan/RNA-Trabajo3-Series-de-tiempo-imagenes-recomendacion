"""Módulo 1: comando único para los experimentos.

  python main.py --modo demo                      (< 2 min en CPU)
  python main.py --modo completo                  (referencia + redes; horas, mejor en GPU)
  python main.py --modo completo --pasos redes    (solo redes, p. ej. en Kaggle)
  python main.py --modo completo --pasos evaluacion   (métricas finales de todos los modelos)

Cualquier parámetro de config/modelos.yaml se cambia sin editar código:
  python main.py --modo demo --set demo.familia=mlp --set demo.config.capas=2
  python main.py --modo completo --set busqueda.intentos=20 --set semillas.n=30
"""
import subprocess
import sys
import time
from pathlib import Path

RAIZ = Path(__file__).resolve().parent
SRC = RAIZ / "src"
sys.path.insert(0, str(SRC))
sys.path.insert(0, str(SRC / "redes"))
import configuracion  # noqa: E402

PASOS = {
    "referencia": [("modelos_referencia", ["ingenuo_estacional.py"]),
                   ("modelos_referencia", ["sarima.py"])],
    "redes": [("redes", ["busqueda.py", "{familia}"]), ("redes", ["semillas.py", "{familia}"]),
              ("redes", ["curvas.py", "{familia}"])],
    "evaluacion": [("evaluacion", ["evaluar.py"])],
}


def correr(carpeta, args, extra):
    print(f"\n=== {' '.join(args)} ===", flush=True)
    r = subprocess.run([sys.executable, *args, *extra], cwd=SRC / carpeta)
    if r.returncode != 0:
        raise SystemExit(f"Falló: {' '.join(args)}")


def completo(conf, a):
    extra = [x for c in a.set for x in ("--set", c)] + ["--config", a.config]
    pasos = ["referencia", "redes", "evaluacion"] if a.pasos == "todo" else [a.pasos]
    for paso in pasos:
        if paso != "redes":
            for carpeta, args in PASOS[paso]:
                correr(carpeta, args, extra)
        else:
            # primero todas las búsquedas, luego todas las semillas (mismo presupuesto)
            for carpeta, plantilla in PASOS[paso]:
                for familia in conf["redes"]["familias"]:
                    correr(carpeta, [x.format(familia=familia) for x in plantilla], extra)


if __name__ == "__main__":
    arg = configuracion.argumentos()
    arg.add_argument("--modo", choices=["demo", "completo"], required=True)
    arg.add_argument("--pasos", choices=["todo", "referencia", "redes", "evaluacion"], default="todo",
                     help="solo para --modo completo")
    a = arg.parse_args()
    conf = configuracion.cargar(a.set, a.config)
    inicio = time.perf_counter()
    if a.modo == "demo":
        import demo
        demo.main(conf, a.set)
    else:
        completo(conf, a)
        print(f"\nModo completo terminado en {time.perf_counter() - inicio:.0f} s")
