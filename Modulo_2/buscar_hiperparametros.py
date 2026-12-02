"""
Módulo 2 - Búsqueda de hiperparámetros con presupuesto explícito.

Prueba una rejilla pequeña de configuraciones (tasa de aprendizaje x dropout, etc.),
cada una entrenada POCAS épocas con UNA semilla, y elige la mejor por F1 macro en
VALIDACIÓN (la prueba no interviene). Reutiliza entrenar.py, así que no duplica
código de entrenamiento.

Registra el presupuesto que pide el enunciado: cuántas configuraciones se entrenaron
y el tiempo total. Con la mejor configuración se corren luego las 30 semillas.

Uso:
    python buscar_hiperparametros.py --cache cache --img-size 160 --modelo resnet18 \
        --epocas 6 --semilla 0 --lr-grid 0.001,0.0003 --dropout-grid 0.3,0.5 --congelar-grid 2

Salida:
    resultados/busqueda_<modelo>.csv    una fila por configuración (F1 val, exactitud val, tiempo)
    resultados/busqueda_<modelo>.json   mejor configuración + presupuesto (nº configs, tiempo total)
"""
import argparse
import csv
import itertools
import json
import subprocess
import sys
import time
from pathlib import Path

RAIZ = Path(__file__).resolve().parent


def lista_floats(s: str) -> list[float]:
    return [float(x) for x in s.split(",") if x != ""]


def lista_ints(s: str) -> list[int]:
    return [int(x) for x in s.split(",") if x != ""]


def main():
    ap = argparse.ArgumentParser(description="Búsqueda de hiperparámetros (Módulo 2)")
    ap.add_argument("--modelo", default="resnet18", choices=["resnet18", "mobilenet_v2", "cnn_scratch"])
    ap.add_argument("--cache", type=Path, default=Path("cache"))
    ap.add_argument("--img-size", type=int, default=160)
    ap.add_argument("--epocas", type=int, default=6, help="Pocas épocas por configuración (búsqueda rápida)")
    ap.add_argument("--semilla", type=int, default=0)
    ap.add_argument("--lr-grid", type=lista_floats, default=[1e-3, 3e-4])
    ap.add_argument("--dropout-grid", type=lista_floats, default=[0.3, 0.5])
    ap.add_argument("--congelar-grid", type=lista_ints, default=[2], help="Solo redes preentrenadas")
    ap.add_argument("--salida", type=Path, default=Path("resultados"))
    args = ap.parse_args()

    args.salida.mkdir(parents=True, exist_ok=True)
    congelar = args.congelar_grid if args.modelo != "cnn_scratch" else [0]
    combinaciones = list(itertools.product(args.lr_grid, args.dropout_grid, congelar))
    print(f"Buscando sobre {len(combinaciones)} configuraciones "
          f"({args.epocas} épocas, 1 semilla cada una) para {args.modelo}...\n")

    t0 = time.perf_counter()
    filas = []
    for i, (lr, dropout, cong) in enumerate(combinaciones, 1):
        etiqueta = f"bus_{i:02d}"
        cmd = [sys.executable, "entrenar.py", "--modelo", args.modelo, "--etiqueta", etiqueta,
               "--semilla", str(args.semilla), "--cache", str(args.cache), "--img-size", str(args.img_size),
               "--epocas", str(args.epocas), "--lr", str(lr), "--dropout", str(dropout),
               "--aug", "--salida", str(args.salida)]
        if args.modelo != "cnn_scratch":
            cmd += ["--congelar-epocas", str(cong)]
        print(f"[{i}/{len(combinaciones)}] lr={lr} dropout={dropout} congelar={cong} ...", flush=True)
        r = subprocess.run(cmd, cwd=RAIZ)
        if r.returncode != 0:
            print(f"  (falló la configuración {i}, se omite)")
            continue
        res = json.loads((args.salida / f"m2_{args.modelo}_{etiqueta}_s{args.semilla}.json").read_text(encoding="utf-8"))
        filas.append({"config": i, "lr": lr, "dropout": dropout, "congelar_epocas": cong,
                      "val_f1_macro": res["val_f1_macro"], "val_accuracy": res["val_accuracy"],
                      "tiempo_seg": res["tiempo_seg"]})
        print(f"    -> F1 val = {res['val_f1_macro']:.4f}")

    tiempo_total = time.perf_counter() - t0
    if not filas:
        sys.exit("Ninguna configuración terminó. ¿Está la caché en el sitio correcto?")

    filas.sort(key=lambda f: f["val_f1_macro"], reverse=True)
    mejor = filas[0]

    with open(args.salida / f"busqueda_{args.modelo}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(filas[0].keys()))
        w.writeheader()
        w.writerows(filas)
    presupuesto = {
        "modelo": args.modelo,
        "configuraciones_probadas": len(combinaciones),
        "configuraciones_completadas": len(filas),
        "epocas_por_config": args.epocas,
        "semilla": args.semilla,
        "tiempo_total_seg": round(tiempo_total, 1),
        "rejilla": {"lr": args.lr_grid, "dropout": args.dropout_grid, "congelar_epocas": congelar},
        "mejor_config": {k: mejor[k] for k in ("lr", "dropout", "congelar_epocas", "val_f1_macro")},
        "criterio": "F1 macro en VALIDACION (la prueba no interviene)",
    }
    (args.salida / f"busqueda_{args.modelo}.json").write_text(
        json.dumps(presupuesto, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n" + "=" * 60)
    print(f"PRESUPUESTO: {len(combinaciones)} configuraciones, {tiempo_total/60:.1f} min en total.")
    print(f"MEJOR (por F1 val): lr={mejor['lr']} dropout={mejor['dropout']} "
          f"congelar={mejor['congelar_epocas']} -> F1 val {mejor['val_f1_macro']:.4f}")
    print(f"Ahora corre las 30 semillas con esa config: "
          f"main.py --modo completo --pasos {'resnet' if args.modelo=='resnet18' else 'cnn'} "
          f"--set {'resnet' if args.modelo=='resnet18' else 'cnn'}.lr={mejor['lr']} ...")


if __name__ == "__main__":
    main()
