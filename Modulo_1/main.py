"""Módulo 1: comando único para los experimentos.

  python main.py --modo app                       (aplicación web: pronóstico, flota y conductores)
  python main.py --modo demo                      (< 2 min en CPU)
  python main.py --modo completo                  (referencia + redes; horas, mejor en GPU)
  python main.py --modo completo --pasos redes    (solo redes, p. ej. en Kaggle)
  python main.py --modo completo --pasos final     (modelo final de cada red -> .pt; minutos)
  python main.py --modo completo --pasos evaluacion   (métricas finales de todos los modelos)
  python main.py --modo completo --pasos negocio      (preguntas de negocio P1-P4 y figuras;
                                                       segundos, no reentrena nada)

Cualquier parámetro de config/modelos.yaml se cambia sin editar código:
  python main.py --modo demo --set demo.familia=mlp --set demo.config.capas=2
  python main.py --modo completo --set busqueda.intentos=20 --set semillas.n=30
"""
import os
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
    "final": [("redes", ["final.py", "{familia}"])],
    "evaluacion": [("evaluacion", ["evaluar.py"])],
    "negocio": [("negocio", ["preguntas.py"]), ("negocio", ["figuras.py"])],
}


def correr(carpeta, args, extra):
    print(f"\n=== {' '.join(args)} ===", flush=True)
    entorno = {**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUTF8": "1"}  # consola Windows
    r = subprocess.run([sys.executable, *args, *extra], cwd=SRC / carpeta, env=entorno)
    if r.returncode != 0:
        raise SystemExit(f"Falló: {' '.join(args)}")


def app(conf, a):
    """Entrena el modelo final de la mejor red si falta y abre la aplicación (Streamlit)."""
    import json
    val = {r: json.loads((RAIZ / "resultados" / "redes" / f"{r}_mejor.json").read_text(
        encoding="utf-8"))["mae_validacion"] for r in conf["redes"]["familias"]
        if (RAIZ / "resultados" / "redes" / f"{r}_mejor.json").exists()}
    mejor = min(val, key=val.get)          # mejor red por MAE de VALIDACIÓN, no de prueba
    if not (RAIZ / "resultados" / "redes" / f"{mejor}_modelo.pt").exists():
        print(f"Falta el modelo final de {mejor}: se entrena una vez (minutos).")
        correr("redes", ["final.py", mejor], ["--config", a.config])
    subprocess.run([sys.executable, "-m", "streamlit", "run", str(RAIZ / "app.py")], cwd=RAIZ)


def completo(conf, a):
    extra = [x for c in a.set for x in ("--set", c)] + ["--config", a.config]
    pasos = ["referencia", "redes", "final", "evaluacion", "negocio"] if a.pasos == "todo" else [a.pasos]
    for paso in pasos:
        if paso == "final":
            for carpeta, plantilla in PASOS[paso]:
                for familia in conf["redes"]["familias"]:
                    guardado = RAIZ / "resultados" / "redes" / f"{familia}_modelo.pt"
                    if guardado.exists() and not a.reentrenar:
                        print(f"\n=== {familia}: modelo final ya guardado (--reentrenar "
                              "para rehacerlo) ===")
                        continue
                    correr(carpeta, [x.format(familia=familia) for x in plantilla], extra)
        elif paso != "redes":
            for carpeta, args in PASOS[paso]:
                correr(carpeta, args, extra)
        else:
            # primero todas las búsquedas, luego todas las semillas (mismo presupuesto)
            for carpeta, plantilla in PASOS[paso]:
                for familia in conf["redes"]["familias"]:
                    correr(carpeta, [x.format(familia=familia) for x in plantilla], extra)


if __name__ == "__main__":
    arg = configuracion.argumentos()
    arg.add_argument("--modo", choices=["app", "demo", "completo"], required=True)
    arg.add_argument("--pasos", choices=["todo", "referencia", "redes", "final", "evaluacion",
                                          "negocio"], default="todo",
                     help="solo para --modo completo")
    arg.add_argument("--reentrenar", action="store_true",
                     help="con --pasos final: rehace el .pt aunque ya exista")
    a = arg.parse_args()
    conf = configuracion.cargar(a.set, a.config)
    inicio = time.perf_counter()
    if a.modo == "app":
        app(conf, a)
    elif a.modo == "demo":
        import demo
        demo.main(conf, a.set)
    else:
        completo(conf, a)
        print(f"\nModo completo terminado en {time.perf_counter() - inicio:.0f} s")
