"""
Fase 1 - Módulo 2: Auditoría de imágenes, análisis descriptivo y detección de duplicados.

Uso:
    python auditoria_datos.py --datos datos_crudos
    python auditoria_datos.py --datos datos_crudos --umbral-hamming 6
"""
import argparse
import hashlib
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image, ImageOps

EXTENSIONES_VALIDAS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def calcular_md5(ruta: Path) -> str:
    """Hash exacto del archivo en disco (detecta copias idénticas byte por byte)."""
    h = hashlib.md5()
    with open(ruta, "rb") as f:
        for bloque in iter(lambda: f.read(65536), b""):
            h.update(bloque)
    return h.hexdigest()


def calcular_dhash(img_gris: Image.Image, tamano: int = 8) -> np.ndarray:
    """
    Difference Hash (64 bits): redimensiona a (tamano + 1) x tamano y compara
    cada píxel con su vecino derecho. Robusto ante cambios leves de brillo,
    resolución y compresión JPEG.
    """
    pequena = img_gris.resize((tamano + 1, tamano), Image.Resampling.LANCZOS)
    pixeles = np.asarray(pequena, dtype=np.int16)
    diferencias = pixeles[:, 1:] > pixeles[:, :-1]
    return diferencias.flatten()  # vector booleano de 64 bits


def bits_a_hex(bits: np.ndarray) -> str:
    """Convierte un vector booleano de 64 bits a cadena hexadecimal de 16 caracteres."""
    entero = 0
    for b in bits:
        entero = (entero << 1) | int(b)
    return f"{entero:016x}"


def auditar_imagenes(ruta_datos: Path) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Recorre las subcarpetas de clases y extrae metadatos y huellas de cada imagen."""
    registros = []
    hashes_orig = []
    hashes_flip = []
    corruptas = []

    carpetas_clase = sorted([p for p in ruta_datos.iterdir() if p.is_dir()])
    if not carpetas_clase:
        raise FileNotFoundError(
            f"No se encontraron subcarpetas de clases dentro de '{ruta_datos}'."
        )

    for carpeta in carpetas_clase:
        clase = carpeta.name
        archivos = sorted(
            p for p in carpeta.rglob("*") if p.suffix.lower() in EXTENSIONES_VALIDAS
        )
        for ruta in archivos:
            try:
                with Image.open(ruta) as img:
                    img.load()
                    ancho, alto = img.size
                    modo = img.mode
                    gris = img.convert("L")
                    arr_gris = np.asarray(gris, dtype=np.float32)

                    brillo = float(arr_gris.mean())
                    contraste = float(arr_gris.std())

                    h_orig = calcular_dhash(gris)
                    h_flip = calcular_dhash(ImageOps.mirror(gris))

                registros.append({
                    "ruta": str(ruta.relative_to(ruta_datos)),
                    "clase": clase,
                    "ancho": ancho,
                    "alto": alto,
                    "resolucion": f"{ancho}x{alto}",
                    "relacion_aspecto": round(ancho / alto, 3),
                    "modo_color": modo,
                    "brillo_medio": round(brillo, 2),
                    "contraste_std": round(contraste, 2),
                    "md5": calcular_md5(ruta),
                    "dhash": bits_a_hex(h_orig),
                    "dhash_flip": bits_a_hex(h_flip),
                })
                hashes_orig.append(h_orig)
                hashes_flip.append(h_flip)
            except Exception as e:
                corruptas.append((str(ruta), str(e)))

    if corruptas:
        print(f"[AVISO] Se encontraron {len(corruptas)} imágenes corruptas o ilegibles:")
        for r, err in corruptas[:10]:
            print(f"  - {r}: {err}")

    df = pd.DataFrame(registros)
    return df, np.array(hashes_orig, dtype=np.uint8), np.array(hashes_flip, dtype=np.uint8)


def detectar_casi_duplicados(
    df: pd.DataFrame,
    hashes_orig: np.ndarray,
    hashes_flip: np.ndarray,
    umbral_hamming: int = 6,
) -> pd.DataFrame:
    """
    Encuentra pares de imágenes con distancia de Hamming <= umbral_hamming
    (comparando original-original y original-espejo).
    """
    n = len(df)
    pares = []
    # Procesamos por bloques para no saturar la RAM si hay miles de imágenes
    bloque = 500
    for i in range(0, n, bloque):
        fin_i = min(i + bloque, n)
        h_i = hashes_orig[i:fin_i]  # (B, 64)

        # Solo comparamos contra j > i para no repetir pares ni compararse consigo misma
        dist_orig = np.count_nonzero(h_i[:, None, :] != hashes_orig[None, i:, :], axis=2)
        dist_flip = np.count_nonzero(h_i[:, None, :] != hashes_flip[None, i:, :], axis=2)
        dist_min = np.minimum(dist_orig, dist_flip)

        filas_loc, cols_rel = np.where(dist_min <= umbral_hamming)
        for fl, cr in zip(filas_loc, cols_rel):
            idx_a = i + fl
            idx_b = i + cr
            if idx_b <= idx_a:
                continue
            es_flip = bool(dist_flip[fl, cr] < dist_orig[fl, cr])
            pares.append({
                "idx_a": idx_a,
                "idx_b": idx_b,
                "ruta_a": df.loc[idx_a, "ruta"],
                "ruta_b": df.loc[idx_b, "ruta"],
                "clase_a": df.loc[idx_a, "clase"],
                "clase_b": df.loc[idx_b, "clase"],
                "distancia_hamming": int(dist_min[fl, cr]),
                "coincidencia_espejo": es_flip,
            })

    return pd.DataFrame(pares)


def graficar_distribucion_clases(df: pd.DataFrame, ruta_salida: Path) -> None:
    conteos = df["clase"].value_counts()
    fig, ax = plt.subplots(figsize=(9, 4.5))
    barras = ax.bar(conteos.index, conteos.values, color="#2b5c8f", edgecolor="black")
    ax.set_title("Distribución de imágenes por clase (Dataset completo)")
    ax.set_xlabel("Clase")
    ax.set_ylabel("Número de imágenes")
    ax.tick_params(axis="x", rotation=20)
    for barra in barras:
        h = barra.get_height()
        pct = 100 * h / len(df)
        ax.text(
            barra.get_x() + barra.get_width() / 2,
            h + len(df) * 0.005,
            f"{int(h)}\n({pct:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=9,
        )
    ax.set_ylim(0, conteos.max() * 1.18)
    fig.tight_layout()
    fig.savefig(ruta_salida, dpi=150)
    plt.close(fig)


def graficar_ejemplos_clases(
    df: pd.DataFrame, ruta_datos: Path, ruta_salida: Path, n_ejemplos: int = 3
) -> None:
    clases = sorted(df["clase"].unique())
    fig, ejes = plt.subplots(len(clases), n_ejemplos, figsize=(3.2 * n_ejemplos, 2.8 * len(clases)))
    if len(clases) == 1:
        ejes = np.expand_dims(ejes, axis=0)

    rng = np.random.RandomState(42)
    for fila, clase in enumerate(clases):
        sub = df[df["clase"] == clase]
        muestra = sub.sample(min(n_ejemplos, len(sub)), random_state=rng)
        for col in range(n_ejemplos):
            ax = ejes[fila, col]
            ax.axis("off")
            if col < len(muestra):
                reg = muestra.iloc[col]
                img = Image.open(ruta_datos / reg["ruta"]).convert("RGB")
                ax.imshow(img)
                if col == 0:
                    ax.set_title(f"{clase}\n({reg['resolucion']})", fontsize=9, fontweight="bold")
                else:
                    ax.set_title(f"{reg['resolucion']}", fontsize=8)
    fig.suptitle("Ejemplos representativos por clase", fontsize=12, y=1.01)
    fig.tight_layout()
    fig.savefig(ruta_salida, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Fase 1 (Módulo 2): Auditoría del dataset de imágenes")
    parser.add_argument("--datos", type=Path, required=True, help="Carpeta raíz con subcarpetas por clase")
    parser.add_argument("--umbral-hamming", type=int, default=6, help="Distancia máxima de dHash (0-64) para marcar casi-duplicados")
    parser.add_argument("--salida", type=Path, default=Path("resultados"), help="Carpeta de salida para CSVs")
    parser.add_argument("--figuras", type=Path, default=Path("figuras"), help="Carpeta de salida para figuras")
    args = parser.parse_args()

    args.salida.mkdir(parents=True, exist_ok=True)
    args.figuras.mkdir(parents=True, exist_ok=True)

    print(f"Escaneando imágenes en: {args.datos.resolve()} ...")
    df, hashes_orig, hashes_flip = auditar_imagenes(args.datos)
    df.to_csv(args.salida / "m2_inventario_imagenes.csv", index=False)

    print("\n" + "=" * 65)
    print("RESUMEN GENERAL DEL DATASET")
    print("=" * 65)
    print(f"Total de imágenes válidas: {len(df):,}")
    print("\nImágenes por clase:")
    resumen_clases = pd.DataFrame({
        "cantidad": df["clase"].value_counts(),
        "porcentaje": (df["clase"].value_counts(normalize=True) * 100).round(2),
    })
    print(resumen_clases.to_string())

    print("\nTop 10 resoluciones más frecuentes:")
    print(df["resolucion"].value_counts().head(10).to_string())

    print("\nModos de color encontrados:")
    print(df["modo_color"].value_counts().to_string())

    print("\nEstadísticas de iluminación por clase (escala de grises 0-255):")
    print(df.groupby("clase")[["brillo_medio", "contraste_std"]].agg(["mean", "std"]).round(2).to_string())

    # Duplicados exactos (MD5)
    n_md5_duplicados = int(df.duplicated(subset=["md5"], keep=False).sum())
    n_grupos_md5 = int(df[df.duplicated(subset=["md5"], keep=False)]["md5"].nunique())
    print("\n" + "=" * 65)
    print("AUDITORÍA DE FUGA DE INFORMACIÓN (DUPLICADOS Y CASI-DUPLICADOS)")
    print("=" * 65)
    print(f"Imágenes con MD5 exactamente idéntico: {n_md5_duplicados:,} (en {n_grupos_md5:,} grupos)")

    # Casi-duplicados (dHash + espejo)
    print(f"Buscando casi-duplicados (dHash Hamming <= {args.umbral_hamming}, incluye reflejo horizontal)...")
    pares = detectar_casi_duplicados(df, hashes_orig, hashes_flip, args.umbral_hamming)
    pares.to_csv(args.salida / "m2_pares_similares.csv", index=False)

    if pares.empty:
        print("No se detectaron pares casi-duplicados bajo este umbral.")
    else:
        mismas_clases = int((pares["clase_a"] == pares["clase_b"]).sum())
        distintas_clases = len(pares) - mismas_clases
        por_espejo = int(pares["coincidencia_espejo"].sum())
        print(f"Pares casi-duplicados detectados: {len(pares):,}")
        print(f"  - Dentro de la misma clase: {mismas_clases:,}")
        print(f"  - En CLASES DISTINTAS (¡posible error de etiquetado!): {distintas_clases:,}")
        print(f"  - Detectados por reflejo horizontal (flip): {por_espejo:,}")

    # Generar figuras base
    graficar_distribucion_clases(df, args.figuras / "m2_distribucion_clases.png")
    graficar_ejemplos_clases(df, args.datos, args.figuras / "m2_ejemplos_clases.png")
    print(f"\nArchivos guardados en '{args.salida}/' y '{args.figuras}/'.")


if __name__ == "__main__":
    main()