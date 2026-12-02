"""
Módulo 2 - Corre entrenar.py con varias semillas dentro de un PRESUPUESTO DE TIEMPO
y resume los resultados (media, desviación, mejor, peor).

Cómo funciona:
  * Ejecuta entrenar.py una vez por semilla (1, 2, 3, ...).
  * Antes de cada corrida estima cuánto tardará (según la más lenta hasta ahora);
    si no cabe en el presupuesto, se detiene. Así NUNCA se pasa de su tiempo.
  * Si ya existe el JSON de una semilla, la salta -> se puede relanzar el mismo comando
    después de un corte (Kaggle, Colab) y continúa donde quedó.
  * Al final (o al detenerse) escribe el resumen con las semillas que sí se completaron.
    Reporten en el informe cuántas semillas se lograron (no digan 30 si fueron menos).

Uso (todo lo que va después de '--' se pasa tal cual a entrenar.py):
    python correr_semillas.py --modelo resnet18 --etiqueta final --semillas 30 \
        --presupuesto-min 25 --salida resultados -- --img-size 224 --epocas 8 --aug --num-workers 4
"""
import argparse
import csv
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np


def resumir(salida: Path, modelo: str, etiqueta: str) -> dict | None:
    patron = f"m2_{modelo}" + (f"_{etiqueta}" if etiqueta else "") + "_s*.json"
    archivos = sorted(salida.glob(patron), key=lambda p: int(p.stem.rsplit("_s", 1)[1]))
    if not archivos:
        return None
    filas = [json.load(open(a, encoding="utf-8")) for a in archivos]
    resumen = {"modelo": modelo, "etiqueta": etiqueta, "n_semillas": len(filas),
               "semillas": [f["semilla"] for f in filas],
               "parametros_totales": filas[0]["parametros_totales"],
               "parametros_entrenables_finales": filas[0]["parametros_entrenables_finales"],
               "tiempo_medio_seg": round(float(np.mean([f["tiempo_seg"] for f in filas])), 1)}
    for m in ["test_accuracy", "test_f1_macro", "val_accuracy", "val_f1_macro"]:
        v = np.array([f[m] for f in filas], dtype=float)
        resumen[m] = {"media": round(float(v.mean()), 4),
                      "desv_std": round(float(v.std(ddof=1)), 4) if len(v) > 1 else None,
                      "mejor": round(float(v.max()), 4), "peor": round(float(v.min()), 4)}
    base = f"m2_{modelo}" + (f"_{etiqueta}" if etiqueta else "")
    with open(salida / f"{base}_resumen_semillas.json", "w", encoding="utf-8") as f:
        json.dump(resumen, f, indent=2, ensure_ascii=False)
    # una fila por semilla: sirve directo para los boxplots
    with open(salida / f"{base}_por_semilla.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["semilla", "test_accuracy", "test_f1_macro", "val_accuracy", "val_f1_macro", "mejor_epoca", "tiempo_seg"])
        for r in filas:
            w.writerow([r["semilla"], r["test_accuracy"], r["test_f1_macro"], r["val_accuracy"],
                        r["val_f1_macro"], r["mejor_epoca"], r["tiempo_seg"]])
    return resumen


def main():
    argv = sys.argv[1:]
    extra = []
    if "--" in argv:
        i = argv.index("--")
        argv, extra = argv[:i], argv[i + 1:]
    ap = argparse.ArgumentParser(description="Corre varias semillas con presupuesto de tiempo")
    ap.add_argument("--modelo", required=True, choices=["resnet18", "mobilenet_v2", "cnn_scratch"])
    ap.add_argument("--etiqueta", default="final")
    ap.add_argument("--semillas", type=int, default=30)
    ap.add_argument("--presupuesto-min", type=float, required=True, help="Minutos máximos para TODO este comando")
    ap.add_argument("--salida", type=Path, default=Path("resultados"))
    ap.add_argument("--script", type=Path, default=Path(__file__).with_name("entrenar.py"))
    args = ap.parse_args(argv)

    args.salida.mkdir(parents=True, exist_ok=True)
    logs = args.salida / "logs"
    logs.mkdir(exist_ok=True)
    base = f"m2_{args.modelo}" + (f"_{args.etiqueta}" if args.etiqueta else "")
    t0 = time.perf_counter()
    presupuesto = args.presupuesto_min * 60
    mas_lenta = 0.0
    hechas = 0

    for s in range(1, args.semillas + 1):
        if (args.salida / f"{base}_s{s}.json").exists():
            print(f"[semilla {s}] ya existe, se salta")
            continue
        transcurrido = time.perf_counter() - t0
        if mas_lenta and transcurrido + 1.15 * mas_lenta > presupuesto:
            print(f"Presupuesto casi agotado ({transcurrido / 60:.1f}/{args.presupuesto_min} min); "
                  f"no cabe otra corrida de ~{mas_lenta / 60:.1f} min. Se detiene en la semilla {s - 1}.")
            break
        cmd = [sys.executable, str(args.script), "--modelo", args.modelo, "--etiqueta", args.etiqueta,
               "--semilla", str(s), "--salida", str(args.salida)] + extra
        t_s = time.perf_counter()
        with open(logs / f"{base}_s{s}.log", "w", encoding="utf-8") as log:
            r = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT)
        dur = time.perf_counter() - t_s
        mas_lenta = max(mas_lenta, dur)
        if r.returncode != 0:
            print(f"[semilla {s}] FALLÓ (código {r.returncode}). Mira {logs / f'{base}_s{s}.log'}")
            break  # un fallo suele repetirse en todas: no gastamos el presupuesto
        res = json.load(open(args.salida / f"{base}_s{s}.json", encoding="utf-8"))
        hechas += 1
        print(f"[semilla {s}] {dur / 60:.1f} min | test acc {res['test_accuracy']} | F1 {res['test_f1_macro']} "
              f"| acumulado {(time.perf_counter() - t0) / 60:.1f} min")

    resumen = resumir(args.salida, args.modelo, args.etiqueta)
    print("\n" + "=" * 60)
    if resumen is None:
        print("No hay resultados que resumir.")
        return
    print(f"RESUMEN {args.modelo} ({resumen['n_semillas']} semillas completadas, "
          f"{resumen['parametros_totales']:,} parámetros)")
    for m in ["test_accuracy", "test_f1_macro"]:
        d = resumen[m]
        print(f"  {m}: media {d['media']} | desv {d['desv_std']} | mejor {d['mejor']} | peor {d['peor']}")


if __name__ == "__main__":
    main()
