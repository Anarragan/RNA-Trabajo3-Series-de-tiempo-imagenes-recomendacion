from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "datos"
FIGURAS_DIR = BASE_DIR / "figuras"
MODELOS_DIR = BASE_DIR / "modelos"
RESULTADOS_DIR = BASE_DIR / "resultados"

for carpeta in [FIGURAS_DIR, MODELOS_DIR, RESULTADOS_DIR]:
    carpeta.mkdir(parents=True, exist_ok=True)

USERS_FILE = DATA_DIR / "Final_Updated_Expanded_Users.csv"
HISTORY_FILE = DATA_DIR / "Final_Updated_Expanded_UserHistory.csv"
REVIEWS_FILE = DATA_DIR / "Final_Updated_Expanded_Reviews.csv"
DEST_FILE = DATA_DIR / "Expanded_Destinations.csv"

SEED = 42
RATING_UMBRAL = 3