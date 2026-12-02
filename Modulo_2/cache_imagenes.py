"""
Módulo 2 - Paso previo al entrenamiento: caché de imágenes redimensionadas.

Lee las imágenes originales UNA sola vez, las redimensiona a img_size x img_size
y guarda un archivo .npz por partición (train / val / test) con:
    X        -> uint8, forma (N, 3, img_size, img_size)
    y        -> int64, etiqueta numérica de cada imagen
    rutas    -> ruta relativa original de cada imagen (para trazabilidad)
Además guarda 'clases.json' con el orden de las clases.

Después, entrenar.py lee estos .npz directamente (segundos en vez de minutos por época).

Uso:
    python cache_imagenes.py --datos datos_crudos --img-size 160
    python cache_imagenes.py --datos datos_crudos --img-size 224   # para redes preentrenadas
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image


def cargar_y_redimensionar(ruta: Path, img_size: int) -> np.ndarray:
    """Abre una imagen, la pasa a RGB y la redimensiona. Devuelve (3, H, W) uint8."""
    with Image.open(ruta) as img:
        img = img.convert("RGB")
        # Mismo criterio que los scripts anteriores: se deforma a cuadrado (sin recortar)
        img = img.resize((img_size, img_size), Image.Resampling.BILINEAR)
        arr = np.asarray(img, dtype=np.uint8)  # (H, W, 3)
    return arr.transpose(2, 0, 1)  # (3, H, W), el formato que espera PyTorch


def main():
    parser = argparse.ArgumentParser(description="Caché de imágenes redimensionadas (Módulo 2)")
    parser.add_argument("--datos", type=Path, required=True, help="Carpeta raíz con las imágenes originales")
    parser.add_argument("--particiones", type=Path, default=Path("resultados/m2_particiones.csv"))
    parser.add_argument("--img-size", type=int, default=160)
    parser.add_argument("--salida", type=Path, default=Path("cache"))
    args = parser.parse_args()

    df = pd.read_csv(args.particiones)
    # Las rutas del CSV se generaron en Windows (con '\'); las normalizamos para que
    # el mismo CSV funcione en Colab/Linux.
    df["ruta"] = df["ruta"].astype(str).str.replace("\\", "/", regex=False)

    clases = sorted(df["clase"].unique())
    mapa = {c: i for i, c in enumerate(clases)}

    carpeta = args.salida / f"img{args.img_size}"
    carpeta.mkdir(parents=True, exist_ok=True)
    with open(carpeta / "clases.json", "w", encoding="utf-8") as f:
        json.dump(clases, f, ensure_ascii=False, indent=2)

    t0 = time.perf_counter()
    for particion in ["train", "val", "test"]:
        sub = df[df["particion"] == particion].reset_index(drop=True)
        X = np.zeros((len(sub), 3, args.img_size, args.img_size), dtype=np.uint8)
        fallidas = []
        for i, ruta in enumerate(sub["ruta"]):
            try:
                X[i] = cargar_y_redimensionar(args.datos / ruta, args.img_size)
            except Exception as e:  # imagen ilegible: la dejamos en ceros y la reportamos
                fallidas.append((ruta, str(e)))
            if (i + 1) % 500 == 0:
                print(f"  [{particion}] {i + 1}/{len(sub)}")
        y = sub["clase"].map(mapa).to_numpy(dtype=np.int64)
        if fallidas:
            print(f"[AVISO] {len(fallidas)} imágenes fallaron en '{particion}':")
            for r, e in fallidas[:5]:
                print(f"   - {r}: {e}")
            # las quitamos para no entrenar con imágenes negras
            malas = {f[0] for f in fallidas}
            ok = np.array([r not in malas for r in sub["ruta"]])
            X, y, sub = X[ok], y[ok], sub[ok].reset_index(drop=True)
        np.savez(carpeta / f"{particion}.npz", X=X, y=y, rutas=sub["ruta"].to_numpy(dtype=str))
        print(f"{particion}: {len(sub)} imágenes -> {carpeta / (particion + '.npz')} "
              f"({X.nbytes / 1e6:.0f} MB en memoria)")

    print(f"\nListo en {time.perf_counter() - t0:.1f} s. Clases: {clases}")


if __name__ == "__main__":
    main()
