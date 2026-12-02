"""Módulo 2: comando único para los experimentos (conducción distractiva).

  python main.py --modo app                 App web: subir imagen -> clase, probabilidades, alerta y Grad-CAM.
  python main.py --modo demo                Demo < 1 min, SIN GPU ni imágenes: regenera las figuras de
                                            análisis (boxplots, curvas, matriz, alertas) desde las
                                            predicciones ya guardadas en resultados/. Corre en un clon limpio.

  python main.py --modo completo --pasos PASO [PASO ...]
      auditoria   Auditoría del dataset y análisis descriptivo (duplicados, iluminación).
      particion   Partición train/val/test sin fuga (por grupos de imágenes similares).
      cache       Caché de imágenes redimensionadas a 160 px (acelera el entrenamiento).
      baseline    Referencia: regresión logística sobre ResNet18 congelada.
      resnet      30 semillas de ResNet18 con ajuste fino.
      cnn         30 semillas de la CNN desde cero.
      final       Modelo final (semilla 42) -> guarda el .pt y las predicciones.
      analisis    Figuras y métricas (requiere predicciones; imágenes para el montaje).
      gradcam     Grad-CAM sobre aciertos y errores.

Ejemplos:
  python main.py --modo completo --pasos auditoria particion cache
  python main.py --modo completo --pasos resnet -- --epocas 8 --presupuesto-min 30   # extra -> correr_semillas.py
  python main.py --modo completo --pasos analisis -- --datos datos_crudos            # extra -> analizar.py

Los pasos que entrenan o usan imágenes necesitan el dataset local (datos_crudos/ o la caché);
no vienen en el repositorio por tamaño. 'demo' y los pasos de análisis sí corren solo con lo guardado.
"""
import argparse
import subprocess
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parent
PRED = "resultados/predicciones/m2_resnet18_modelo_s42.npz"

# paso -> (script, argumentos por defecto). Los extra tras '--' se añaden al final.
PASOS = {
    "auditoria": ("auditoria_datos.py", ["--datos", "datos_crudos"]),
    "particion": ("particion_sin_fuga.py", []),
    "cache":     ("cache_imagenes.py", ["--datos", "datos_crudos", "--img-size", "160"]),
    "baseline":  ("baseline_logistica.py", ["--datos", "datos_crudos"]),
    "resnet":    ("correr_semillas.py", ["--modelo", "resnet18", "--etiqueta", "final",
                                         "--semillas", "30", "--presupuesto-min", "60", "--salida", "resultados",
                                         "--", "--cache", "cache", "--img-size", "160", "--epocas", "12",
                                         "--congelar-epocas", "2", "--aug"]),
    "cnn":       ("correr_semillas.py", ["--modelo", "cnn_scratch", "--etiqueta", "final",
                                         "--semillas", "30", "--presupuesto-min", "35", "--salida", "resultados",
                                         "--", "--cache", "cache", "--img-size", "160", "--epocas", "40", "--aug"]),
    "final":     ("entrenar.py", ["--modelo", "resnet18", "--etiqueta", "modelo", "--semilla", "42",
                                  "--guardar-pesos", "--salida", "resultados", "--cache", "cache",
                                  "--img-size", "160", "--epocas", "12", "--congelar-epocas", "2", "--aug"]),
    "analisis":  ("analizar.py", ["--pred", PRED]),
    "gradcam":   ("gradcam.py", ["--raiz", "."]),
}


def correr(script: str, args: list[str]) -> None:
    print(f"\n=== python {script} {' '.join(args)} ===", flush=True)
    r = subprocess.run([sys.executable, script, *args], cwd=RAIZ)
    if r.returncode != 0:
        raise SystemExit(f"Falló: {script} (código {r.returncode})")


def main():
    # separa los argumentos extra (tras '--') que se pasan tal cual al script del paso
    argv, extra = sys.argv[1:], []
    if "--" in argv:
        i = argv.index("--")
        argv, extra = argv[:i], argv[i + 1:]

    ap = argparse.ArgumentParser(description="Módulo 2 - comando único", add_help=True)
    ap.add_argument("--modo", choices=["app", "demo", "completo"], required=True)
    ap.add_argument("--pasos", nargs="+", choices=list(PASOS), help="Pasos a correr en --modo completo")
    args = ap.parse_args(argv)

    if args.modo == "app":
        print("Abriendo la app web (Ctrl+C para cerrar)…")
        subprocess.run([sys.executable, "-m", "streamlit", "run", "app_modulo2.py"], cwd=RAIZ)
        return

    if args.modo == "demo":
        # No entrena ni necesita imágenes: regenera las figuras desde las predicciones guardadas.
        if not (RAIZ / PRED).exists():
            raise SystemExit(f"Falta {PRED}. Corre antes: python main.py --modo completo --pasos final")
        correr("analizar.py", ["--pred", PRED, *extra])
        print("\nDemo lista: revisa la carpeta figuras/.")
        return

    # modo completo
    if not args.pasos:
        ap.error("--modo completo requiere --pasos (p. ej. --pasos auditoria particion)")
    for paso in args.pasos:
        script, por_defecto = PASOS[paso]
        # los extra solo se añaden si se pidió un único paso (evita mezclarlos entre scripts distintos)
        args_finales = por_defecto + (extra if len(args.pasos) == 1 else [])
        correr(script, args_finales)


if __name__ == "__main__":
    main()
