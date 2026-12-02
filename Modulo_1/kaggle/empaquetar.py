"""Crea kaggle/modulo1_kaggle.zip con lo necesario para las redes (sin los datos mensuales).

Usa zipfile con rutas separadas por '/', que es lo que exige Kaggle (Compress-Archive de
Windows PowerShell 5.1 escribe '\' y Kaggle rechaza el archivo).
Uso: python kaggle/empaquetar.py
"""
import zipfile
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]          # Modulo_1
SALIDA = RAIZ / "kaggle" / "modulo1_kaggle.zip"
INCLUIR = [RAIZ / "data" / "base_demanda.csv", RAIZ / "resultados" / "presupuesto.csv",
           RAIZ / "main.py"]
INCLUIR += sorted((RAIZ / "config").glob("*.yaml"))
# mejores configuraciones de la búsqueda (para curvas.py sin repetir la búsqueda)
INCLUIR += sorted((RAIZ / "resultados" / "redes").glob("*_mejor.json"))
INCLUIR += sorted((RAIZ / "data" / "externos").glob("*.csv"))
INCLUIR += sorted(p for p in (RAIZ / "src").rglob("*.py") if "__pycache__" not in p.parts)

with zipfile.ZipFile(SALIDA, "w", zipfile.ZIP_DEFLATED) as z:
    for p in INCLUIR:
        z.write(p, "Modulo_1/" + p.relative_to(RAIZ).as_posix())
print(f"Listo: {SALIDA} ({len(INCLUIR)} archivos)")
