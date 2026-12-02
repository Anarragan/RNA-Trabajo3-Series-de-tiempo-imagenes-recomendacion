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

MODELO_CANONICO = MODELOS_DIR / "modelo_twotower_bpr.pt"

# Semilla y partición
SEED = 42
RATING_UMBRAL = 3
TOP_K = 10

# Hiperparámetros Red Neuronal Two-Tower BPR
EMB_DIM = 32
HIDDEN_DIM = 64
NUM_NEGATIVOS = 5
BATCH_SIZE = 64
EPOCHS = 40
LR = 0.001
WEIGHT_DECAY = 0.0005
DROPOUT = 0.25
PATIENCE = 7
COLD_DROPOUT = 0.30

# Espacio de búsqueda de hiperparámetros (6 configuraciones)
ESPACIO_BUSQUEDA_HP = [
    {"config_id": "C1_emb16_lr0.003_drop0.20", "emb_dim": 16, "hidden_dim": 32, "lr": 0.003, "dropout": 0.20},
    {"config_id": "C2_emb16_lr0.001_drop0.25", "emb_dim": 16, "hidden_dim": 32, "lr": 0.001, "dropout": 0.25},
    {"config_id": "C3_emb32_lr0.003_drop0.25", "emb_dim": 32, "hidden_dim": 64, "lr": 0.003, "dropout": 0.25},
    {"config_id": "C4_emb32_lr0.001_drop0.25", "emb_dim": 32, "hidden_dim": 64, "lr": 0.001, "dropout": 0.25},
    {"config_id": "C5_emb32_lr0.001_drop0.35", "emb_dim": 32, "hidden_dim": 64, "lr": 0.001, "dropout": 0.35},
    {"config_id": "C6_emb64_lr0.001_drop0.30", "emb_dim": 64, "hidden_dim": 128, "lr": 0.001, "dropout": 0.30},
]

# Evaluación multi-semilla (comparar.py y red_neuronal.py)
NUM_SEMILLAS = 30
NUM_SEMILLAS_DEMO = 5

# Parámetros de simulación de negocio (negocio.py)
NUM_CLUSTERS = 5
CTR_ESTIMADO = 0.05
CVR_ESTIMADO = 0.10
PROPORCION_AUDIENCIA = 0.20
