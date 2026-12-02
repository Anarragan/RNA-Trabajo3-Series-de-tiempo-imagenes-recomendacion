"""Módulo 2: comando único para los experimentos (conducción distractiva).

Todos los hiperparámetros están en config.yaml. Se cambian ahí, o al vuelo con --set:
    python main.py --modo completo --pasos resnet --set resnet.epocas=5 --set resnet.aug=false

  python main.py --modo app                 App web: subir imagen -> clase, probabilidades, alerta y Grad-CAM.
  python main.py --modo demo                Demo < 1 min, SIN GPU ni imágenes: regenera las figuras de
                                            análisis desde las predicciones guardadas (corre en un clon limpio).
                                            El umbral de alerta sale de config.yaml (alertas.umbral).

  python main.py --modo completo --pasos PASO [PASO ...]
      auditoria   Auditoría del dataset y análisis descriptivo.
      particion   Partición train/val/test sin fuga.
      cache       Caché de imágenes redimensionadas.
      baseline    Referencia: logística sobre ResNet18 congelada.
      busqueda    Búsqueda de hiperparámetros (lr, dropout…) elegida por F1 en validación, con presupuesto.
      resnet      30 semillas de ResNet18 con ajuste fino.
      cnn         30 semillas de la CNN desde cero.
      final       Modelo final (semilla 42) -> guarda el .pt y las predicciones.
      analisis    Figuras y métricas.
      gradcam     Grad-CAM sobre aciertos y errores.

Ejemplos de demostración en vivo:
  python main.py --modo completo --pasos resnet --set resnet.epocas=5     # entrena más rápido
  python main.py --modo demo --set alertas.umbral=0.5                     # cambia la política de alerta
  python main.py --modo completo --pasos cnn --set cnn.lr=0.0003          # otra tasa de aprendizaje

Los pasos que entrenan o usan imágenes necesitan el dataset local (datos_crudos/ o la caché);
no vienen en el repositorio por tamaño. 'demo' y 'analisis' corren solo con lo guardado.
"""
import argparse
import subprocess
import sys
from pathlib import Path

try:
    import yaml
except ImportError:
    sys.exit("Falta PyYAML. Instala:  pip install -r requirements.txt")

RAIZ = Path(__file__).resolve().parent
CONFIG = RAIZ / "config.yaml"
PRED = "resultados/predicciones/m2_resnet18_modelo_s42.npz"


def cargar_config(overrides: list[str]) -> dict:
    """Lee config.yaml y aplica los --set seccion.clave=valor."""
    cfg = yaml.safe_load(CONFIG.read_text(encoding="utf-8")) if CONFIG.exists() else {}
    for o in overrides:
        if "=" not in o:
            sys.exit(f"--set mal escrito: '{o}'. Usa seccion.clave=valor")
        clave, valor = o.split("=", 1)
        nodo = cfg
        partes = clave.split(".")
        for p in partes[:-1]:
            nodo = nodo.setdefault(p, {})
        nodo[partes[-1]] = yaml.safe_load(valor)  # convierte 5 -> int, true -> bool, 0.5 -> float
    return cfg


def bandera(args: list[str], nombre: str, valor) -> None:
    """Añade --nombre valor (o solo --nombre si es un booleano verdadero)."""
    if isinstance(valor, bool):
        if valor:
            args.append(f"--{nombre}")
    else:
        args += [f"--{nombre}", str(valor)]


def construir_args(paso: str, cfg: dict) -> tuple[str, list[str]]:
    """Traduce la sección de config.yaml del paso a los argumentos de su script."""
    img = cfg.get("cache", {}).get("img_size", 160)
    if paso == "auditoria":
        return "auditoria_datos.py", ["--datos", "datos_crudos"]
    if paso == "particion":
        p = cfg.get("particion", {})
        return "particion_sin_fuga.py", ["--umbral-max", str(p.get("umbral_max", 3)),
                                         "--semilla", str(p.get("semilla", 42))]
    if paso == "cache":
        return "cache_imagenes.py", ["--datos", "datos_crudos", "--img-size", str(img)]
    if paso == "baseline":
        b = cfg.get("baseline", {})
        return "baseline_logistica.py", ["--datos", "datos_crudos", "--backbone", b.get("backbone", "resnet18"),
                                         "--c-reg", str(b.get("c_reg", 1.0))]
    if paso in ("resnet", "cnn"):
        s = cfg.get(paso, {})
        modelo = "resnet18" if paso == "resnet" else "cnn_scratch"
        base = ["--modelo", modelo, "--etiqueta", "final", "--semillas", str(s.get("semillas", 30)),
                "--presupuesto-min", str(s.get("presupuesto_min", 60 if paso == "resnet" else 35)),
                "--salida", "resultados", "--", "--cache", "cache", "--img-size", str(img),
                "--epocas", str(s.get("epocas", 12 if paso == "resnet" else 40)),
                "--lr", str(s.get("lr", 1e-3)), "--dropout", str(s.get("dropout", 0.3))]
        if paso == "resnet":
            base += ["--congelar-epocas", str(s.get("congelar_epocas", 2)),
                     "--lr-backbone-factor", str(s.get("lr_backbone_factor", 0.1))]
        else:
            base += ["--canales-base", str(s.get("canales_base", 32))]
        if s.get("aug", True):
            base.append("--aug")
        return "correr_semillas.py", base
    if paso == "final":
        f = cfg.get("final", {})
        args = ["--modelo", f.get("modelo", "resnet18"), "--etiqueta", "modelo",
                "--semilla", str(f.get("semilla", 42)), "--guardar-pesos", "--salida", "resultados",
                "--cache", "cache", "--img-size", str(img), "--epocas", str(f.get("epocas", 12)),
                "--congelar-epocas", str(f.get("congelar_epocas", 2)), "--aug"]
        return "entrenar.py", args
    if paso == "analisis":
        a = cfg.get("alertas", {})
        args = ["--pred", PRED, "--datos", "datos_crudos"]
        bandera(args, "umbral", a.get("umbral", 0.82))
        bandera(args, "objetivo-recall", a.get("objetivo_recall", 0.95))
        return "analizar.py", args
    if paso == "busqueda":
        b = cfg.get("busqueda", {})
        comas = lambda v: ",".join(str(x) for x in v)
        return "buscar_hiperparametros.py", [
            "--modelo", b.get("modelo", "resnet18"), "--cache", "cache", "--img-size", str(img),
            "--epocas", str(b.get("epocas", 6)), "--semilla", str(b.get("semilla", 0)),
            "--lr-grid", comas(b.get("lr", [1e-3, 3e-4])),
            "--dropout-grid", comas(b.get("dropout", [0.3, 0.5])),
            "--congelar-grid", comas(b.get("congelar_epocas", [2]))]
    if paso == "gradcam":
        return "gradcam.py", ["--raiz", "."]
    raise ValueError(paso)


def correr(script: str, args: list[str]) -> None:
    print(f"\n=== python {script} {' '.join(args)} ===", flush=True)
    r = subprocess.run([sys.executable, script, *args], cwd=RAIZ)
    if r.returncode != 0:
        raise SystemExit(f"Falló: {script} (código {r.returncode})")


PASOS = ["auditoria", "particion", "cache", "baseline", "busqueda", "resnet", "cnn", "final", "analisis", "gradcam"]


def main():
    ap = argparse.ArgumentParser(description="Módulo 2 - comando único")
    ap.add_argument("--modo", choices=["app", "demo", "completo"], required=True)
    ap.add_argument("--pasos", nargs="+", choices=PASOS, help="Pasos a correr en --modo completo")
    ap.add_argument("--set", dest="overrides", action="append", default=[], metavar="seccion.clave=valor",
                    help="Cambia un hiperparámetro de config.yaml sin editarlo (repetible)")
    args = ap.parse_args()
    cfg = cargar_config(args.overrides)

    if args.modo == "app":
        print("Abriendo la app web (Ctrl+C para cerrar)…")
        subprocess.run([sys.executable, "-m", "streamlit", "run", "app_modulo2.py"], cwd=RAIZ)
        return

    if args.modo == "demo":
        if not (RAIZ / PRED).exists():
            raise SystemExit(f"Falta {PRED}. Corre antes: python main.py --modo completo --pasos final")
        a = cfg.get("alertas", {})
        args_demo = ["--pred", PRED]       # sin --datos: omite el montaje (no necesita imágenes)
        bandera(args_demo, "umbral", a.get("umbral", 0.82))
        bandera(args_demo, "objetivo-recall", a.get("objetivo_recall", 0.95))
        correr("analizar.py", args_demo)
        print("\nDemo lista: revisa la carpeta figuras/.")
        return

    if not args.pasos:
        ap.error("--modo completo requiere --pasos (p. ej. --pasos auditoria particion)")
    for paso in args.pasos:
        script, args_paso = construir_args(paso, cfg)
        correr(script, args_paso)


if __name__ == "__main__":
    main()
