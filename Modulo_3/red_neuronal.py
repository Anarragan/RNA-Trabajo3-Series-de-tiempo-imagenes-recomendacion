import os
import copy
import random
import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

from config import MODELOS_DIR, RESULTADOS_DIR, SEED
from preparacion_datos import cargar_y_particionar
from preprocesamiento import preprocesar_features

# ============================================================
# 1. CONFIGURACIÓN POR DEFECTO
# ============================================================

EMB_DIM = 32
HIDDEN_DIM = 64

NUM_NEGATIVOS = 5
BATCH_SIZE = 64
EPOCHS = 40

LR = 0.001
WEIGHT_DECAY = 0.0005
DROPOUT = 0.25

PATIENCE = 7
TOP_K = 10
N_CORRIDAS = 30
COLD_DROPOUT = 0.30

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

os.makedirs(MODELOS_DIR, exist_ok=True)
os.makedirs(RESULTADOS_DIR, exist_ok=True)


# ============================================================
# 2. REPRODUCIBILIDAD Y CONTEO DE PARÁMETROS
# ============================================================

def fijar_semilla(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def contar_parametros(model: nn.Module) -> int:
    """Retorna el número total de parámetros entrenables de la red neuronal."""
    return int(sum(p.numel() for p in model.parameters() if p.requires_grad))


# ============================================================
# 3. PREPARACIÓN DE DATOS
# ============================================================

def preparar_datos():
    datos = cargar_y_particionar()
    prep = preprocesar_features(datos)

    def convertir(df):
        if df.empty:
            return {}
        return (
            df.groupby("u_idx")["i_idx"]
            .apply(lambda x: set(x.astype(int)))
            .to_dict()
        )

    train_user_items = convertir(datos["train_df"])
    val_user_items = convertir(datos["val_df"])
    test_user_items = convertir(datos["test_df"])
    all_positive_items = convertir(datos["inter"])

    user_features = np.asarray(prep["user_features"], dtype=np.float32)
    item_features = np.asarray(prep["item_features"], dtype=np.float32)

    if not np.isfinite(user_features).all() or not np.isfinite(item_features).all():
        raise ValueError("Los atributos contienen valores NaN o infinitos.")

    return {
        "train_df": datos["train_df"],
        "val_df": datos["val_df"],
        "test_df": datos["test_df"],
        "users_df": datos["users"],
        "dest_df": datos["dest"],
        "user_features": user_features,
        "item_features": item_features,
        "train_user_items": train_user_items,
        "val_user_items": val_user_items,
        "test_user_items": test_user_items,
        "all_positive_items": all_positive_items,
        "n_users": int(datos["n_users"]),
        "n_items": int(datos["n_items"]),
    }


# ============================================================
# 4. DATASET BPR
# ============================================================

class BPRDataset(Dataset):
    def __init__(self, train_df, n_items, positivos, num_neg=5, seed=42):
        self.users = train_df["u_idx"].to_numpy(dtype=int)
        self.items = train_df["i_idx"].to_numpy(dtype=int)
        self.n_items = n_items
        self.positivos = positivos
        self.num_neg = num_neg
        self.rng = np.random.default_rng(seed)

        frecuencia = (
            train_df["i_idx"]
            .value_counts()
            .reindex(range(n_items), fill_value=0)
            .values.astype(float)
        )
        probs = np.power(frecuencia + 1.0, 0.75)
        self.probs = probs / probs.sum()

        self.candidatos = {}
        for u in np.unique(self.users):
            vistos = self.positivos.get(int(u), set())
            self.candidatos[int(u)] = np.array(
                [i for i in range(self.n_items) if i not in vistos], dtype=int
            )

    def __len__(self):
        return len(self.users)

    def __getitem__(self, idx):
        u = int(self.users[idx])
        pos = int(self.items[idx])
        candidatos = self.candidatos[u]

        if len(candidatos) == 0:
            negativos = np.full(self.num_neg, pos, dtype=int)
        else:
            probs = self.probs[candidatos]
            probs = probs / probs.sum()
            negativos = self.rng.choice(
                candidatos,
                size=self.num_neg,
                replace=len(candidatos) < self.num_neg,
                p=probs,
            )

        return (
            torch.tensor(u, dtype=torch.long),
            torch.tensor(pos, dtype=torch.long),
            torch.tensor(negativos, dtype=torch.long),
        )


# ============================================================
# 5. ARQUITECTURA TWO-TOWER PARAMETRIZABLE
# ============================================================

class TwoTowerBPR(nn.Module):
    def __init__(
        self,
        n_users: int,
        n_items: int,
        u_dim: int,
        i_dim: int,
        emb_dim: int = EMB_DIM,
        hidden_dim: int = HIDDEN_DIM,
        dropout: float = DROPOUT,
        cold_dropout: float = COLD_DROPOUT,
    ):
        super().__init__()
        self.n_users = n_users
        self.n_items = n_items
        self.emb_dim = emb_dim
        self.hidden_dim = hidden_dim
        self.cold_dropout = cold_dropout

        self.u_emb = nn.Embedding(n_users, emb_dim)
        self.i_emb = nn.Embedding(n_items, emb_dim)

        self.u_tower = nn.Sequential(
            nn.Linear(emb_dim + u_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, emb_dim),
        )

        self.i_tower = nn.Sequential(
            nn.Linear(emb_dim + i_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, emb_dim),
        )

        nn.init.xavier_uniform_(self.u_emb.weight)
        nn.init.xavier_uniform_(self.i_emb.weight)

    def encode_user(self, ids, features, cold=False):
        emb = self.u_emb(ids)
        if cold:
            emb = torch.zeros_like(emb)
        x = torch.cat([emb, features], dim=1)
        return F.normalize(self.u_tower(x), p=2, dim=1)

    def encode_item(self, ids, features):
        emb = self.i_emb(ids)
        x = torch.cat([emb, features], dim=1)
        return F.normalize(self.i_tower(x), p=2, dim=1)

    def forward(self, users, positives, negatives, user_features, item_features):
        user_features_batch = user_features[users]
        mask = torch.rand(len(users), device=users.device) < self.cold_dropout
        user_emb = self.u_emb(users).masked_fill(mask.unsqueeze(1), 0.0)

        user_vec = F.normalize(
            self.u_tower(torch.cat([user_emb, user_features_batch], dim=1)),
            p=2,
            dim=1,
        )
        pos_vec = self.encode_item(positives, item_features[positives])

        batch, n_neg = negatives.shape
        neg_ids = negatives.reshape(-1)
        neg_vec = self.encode_item(neg_ids, item_features[neg_ids]).reshape(batch, n_neg, self.emb_dim)

        pos_scores = (user_vec * pos_vec).sum(dim=1) * 5.0
        neg_scores = (user_vec.unsqueeze(1) * neg_vec).sum(dim=2) * 5.0
        return pos_scores, neg_scores

    def score_all(self, user_features, item_features, cold=False):
        self.eval()
        users = torch.arange(self.n_users, device=user_features.device)
        items = torch.arange(self.n_items, device=item_features.device)
        u_vec = self.encode_user(users, user_features, cold=cold)
        i_vec = self.encode_item(items, item_features)
        return u_vec @ i_vec.T


# ============================================================
# 6. PÉRDIDA BPR Y EVALUACIÓN
# ============================================================

def bpr_loss(pos, neg):
    return -F.logsigmoid(pos.unsqueeze(1) - neg).mean()


def evaluar(scores, relevantes, vistos=None, k=TOP_K):
    precision, recall, ndcg = [], [], []
    recomendados = set()

    for u, items_relevantes in relevantes.items():
        if not items_relevantes:
            continue
        puntuaciones = scores[u].copy()
        if vistos is not None:
            items_vistos = vistos.get(u, set())
            if items_vistos:
                puntuaciones[list(items_vistos)] = -np.inf

        ranking = np.argsort(-puntuaciones)[:k]
        hits = np.array([int(i in items_relevantes) for i in ranking])

        precision.append(hits.sum() / k)
        recall.append(hits.sum() / len(items_relevantes))

        dcg = np.sum(hits / np.log2(np.arange(2, len(hits) + 2)))
        ideal = min(k, len(items_relevantes))
        idcg = np.sum(1.0 / np.log2(np.arange(2, ideal + 2))) if ideal > 0 else 0.0
        ndcg.append(dcg / idcg if idcg > 0 else 0.0)
        recomendados.update(ranking.tolist())

    if not precision:
        return {f"Precision@{k}": 0.0, f"Recall@{k}": 0.0, f"NDCG@{k}": 0.0, "Cobertura": 0.0}

    return {
        f"Precision@{k}": float(np.mean(precision)),
        f"Recall@{k}": float(np.mean(recall)),
        f"NDCG@{k}": float(np.mean(ndcg)),
        "Cobertura": len(recomendados) / scores.shape[1],
    }


def recomendar_nn(u_idx, all_u_vec, all_i_vec, train_user_items, k=TOP_K, filtrar_vistos=True):
    """Compatibilidad directa con módulos externos (ej. negocio.py y app web)."""
    scores = all_u_vec[u_idx] @ all_i_vec.T
    if filtrar_vistos:
        vistos = list(train_user_items.get(u_idx, set()))
        scores[vistos] = -np.inf
    return np.argsort(-scores)[:k].tolist()


# ============================================================
# 7. ENTRENAMIENTO DE UNA CORRIDA
# ============================================================

def entrenar_una_corrida(
    datos,
    seed: int = SEED,
    emb_dim: int = EMB_DIM,
    hidden_dim: int = HIDDEN_DIM,
    lr: float = LR,
    weight_decay: float = WEIGHT_DECAY,
    dropout: float = DROPOUT,
    epochs: int = EPOCHS,
    num_negativos: int = NUM_NEGATIVOS,
    batch_size: int = BATCH_SIZE,
    patience: int = PATIENCE,
    verbose: bool = True,
):
    fijar_semilla(seed)

    uf = torch.tensor(datos["user_features"], dtype=torch.float32, device=DEVICE)
    itf = torch.tensor(datos["item_features"], dtype=torch.float32, device=DEVICE)

    dataset = BPRDataset(
        datos["train_df"],
        datos["n_items"],
        datos["all_positive_items"],
        num_neg=num_negativos,
        seed=seed,
    )
    generador = torch.Generator().manual_seed(seed)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, generator=generador, num_workers=0)

    model = TwoTowerBPR(
        datos["n_users"],
        datos["n_items"],
        uf.shape[1],
        itf.shape[1],
        emb_dim=emb_dim,
        hidden_dim=hidden_dim,
        dropout=dropout,
    ).to(DEVICE)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    mejor_ndcg = -1.0
    mejor_estado = None
    mejor_epoca = 0
    paciencia_actual = 0
    historial = []

    for epoch in range(1, epochs + 1):
        model.train()
        losses = []
        for users, pos, neg in loader:
            users, pos, neg = users.to(DEVICE), pos.to(DEVICE), neg.to(DEVICE)
            optimizer.zero_grad()
            ps, ns = model(users, pos, neg, uf, itf)
            loss = bpr_loss(ps, ns)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()
            losses.append(loss.item())

        model.eval()
        with torch.no_grad():
            val_scores = model.score_all(uf, itf).detach().cpu().numpy()

        metricas_val = evaluar(val_scores, datos["val_user_items"], datos["train_user_items"], k=TOP_K)
        ndcg_val = metricas_val[f"NDCG@{TOP_K}"]
        loss_prom = float(np.mean(losses)) if losses else 0.0

        historial.append({
            "epoca": epoch,
            "loss": loss_prom,
            "val_ndcg": ndcg_val,
            "val_precision": metricas_val[f"Precision@{TOP_K}"],
            "val_recall": metricas_val[f"Recall@{TOP_K}"],
        })

        if verbose:
            print(f"Semilla {seed} | Época {epoch:02d}/{epochs} | Loss: {loss_prom:.4f} | NDCG@10 Val: {ndcg_val:.5f}")

        if ndcg_val > mejor_ndcg + 1e-6:
            mejor_ndcg = ndcg_val
            mejor_estado = copy.deepcopy(model.state_dict())
            mejor_epoca = epoch
            paciencia_actual = 0
        else:
            paciencia_actual += 1

        if paciencia_actual >= patience:
            if verbose:
                print(f"Early stopping en época {epoch} (mejor época: {mejor_epoca}).")
            break

    if mejor_estado is not None:
        model.load_state_dict(mejor_estado)

    return model, historial, mejor_ndcg, mejor_epoca


# ============================================================
# 8. BÚSQUEDA DE HIPERPARÁMETROS (PRESUPUESTO EXPLÍCITO)
# ============================================================

def buscar_hiperparametros(datos, seed: int = SEED) -> pd.DataFrame:
    """Evalúa 6 configuraciones explícitas sobre validación para justificar la arquitectura final."""
    espacio_busqueda = [
        {"config_id": "C1_emb16_lr0.003_drop0.20", "emb_dim": 16, "hidden_dim": 32, "lr": 0.003, "dropout": 0.20},
        {"config_id": "C2_emb16_lr0.001_drop0.25", "emb_dim": 16, "hidden_dim": 32, "lr": 0.001, "dropout": 0.25},
        {"config_id": "C3_emb32_lr0.003_drop0.25", "emb_dim": 32, "hidden_dim": 64, "lr": 0.003, "dropout": 0.25},
        {"config_id": "C4_emb32_lr0.001_drop0.25", "emb_dim": 32, "hidden_dim": 64, "lr": 0.001, "dropout": 0.25},
        {"config_id": "C5_emb32_lr0.001_drop0.35", "emb_dim": 32, "hidden_dim": 64, "lr": 0.001, "dropout": 0.35},
        {"config_id": "C6_emb64_lr0.001_drop0.30", "emb_dim": 64, "hidden_dim": 128, "lr": 0.001, "dropout": 0.30},
    ]

    print("\n" + "=" * 65)
    print(f"BÚSQUEDA DE HIPERPARÁMETROS EN VALIDACIÓN ({len(espacio_busqueda)} CONFIGURACIONES)")
    print("=" * 65)

    registros = []
    for cfg in espacio_busqueda:
        t0 = time.time()
        model, _, mejor_val_ndcg, mejor_epoca = entrenar_una_corrida(
            datos,
            seed=seed,
            emb_dim=cfg["emb_dim"],
            hidden_dim=cfg["hidden_dim"],
            lr=cfg["lr"],
            dropout=cfg["dropout"],
            epochs=EPOCHS,
            verbose=False,
        )
        tiempo_s = time.time() - t0
        params = contar_parametros(model)
        registros.append({
            "Configuracion": cfg["config_id"],
            "emb_dim": cfg["emb_dim"],
            "hidden_dim": cfg["hidden_dim"],
            "lr": cfg["lr"],
            "dropout": cfg["dropout"],
            "Parametros_Entrenables": params,
            "Mejor_Epoca": mejor_epoca,
            "Val_NDCG@10": round(mejor_val_ndcg, 5),
            "Tiempo_s": round(tiempo_s, 2),
        })
        print(
            f"{cfg['config_id']:26s} | Params: {params:6d} | "
            f"Época: {mejor_epoca:2d} | Val NDCG@10: {mejor_val_ndcg:.5f} | {tiempo_s:.2f}s"
        )

    df_hp = pd.DataFrame(registros).sort_values("Val_NDCG@10", ascending=False).reset_index(drop=True)
    df_hp.to_csv(os.path.join(RESULTADOS_DIR, "busqueda_hiperparametros.csv"), index=False)
    return df_hp


# ============================================================
# 9. BASELINE POPULARIDAD, PERFILES Y ACTIVIDAD
# ============================================================

def scores_popularidad(datos):
    frecuencia = (
        datos["train_df"]["i_idx"]
        .value_counts()
        .reindex(range(datos["n_items"]), fill_value=0)
        .values
    )
    return np.tile(frecuencia.astype(float), (datos["n_users"], 1))


def generar_recomendaciones(scores, datos, cantidad=5, k=TOP_K):
    """Genera Top-K para 5 perfiles distintos incluyendo preferencias, historial y nombres de destino."""
    resultados = []
    users_df = datos["users_df"]
    dest_df = datos["dest_df"]

    usuarios_disponibles = sorted(datos["train_user_items"].keys())
    paso = max(1, len(usuarios_disponibles) // cantidad)
    usuarios_seleccionados = [usuarios_disponibles[i * paso] for i in range(cantidad)]

    for u in usuarios_seleccionados:
        u_row = users_df.iloc[u]
        vistos = datos["train_user_items"].get(u, set())
        historial_nombres = [
            f"{dest_df.iloc[i]['Name']} ({dest_df.iloc[i]['Type']})" for i in sorted(vistos)
        ]

        puntuaciones = scores[u].copy()
        if vistos:
            puntuaciones[list(vistos)] = -np.inf

        top = np.argsort(-puntuaciones)[:k]
        for posicion, item in enumerate(top, start=1):
            d_row = dest_df.iloc[int(item)]
            resultados.append({
                "usuario_idx": int(u),
                "UserID": int(u_row["UserID"]),
                "Preferencias_Usuario": str(u_row["Preferences"]),
                "Historial_Train": "; ".join(historial_nombres),
                "posicion": posicion,
                "destino_idx": int(item),
                "DestinationID": int(d_row["DestinationID"]),
                "Destino_Recomendado": str(d_row["Name"]),
                "Tipo_Destino": str(d_row["Type"]),
                "Estado_Destino": str(d_row["State"]),
                "puntuacion": float(scores[u, item]),
            })

    return pd.DataFrame(resultados)


def analizar_actividad(scores, datos, k=TOP_K):
    interacciones = datos["train_df"].groupby("u_idx").size()
    usuarios_test = list(datos["test_user_items"].keys())
    registros = []

    for u in usuarios_test:
        relevantes = datos["test_user_items"].get(u, set())
        if not relevantes:
            continue
        puntuaciones = scores[u].copy()
        vistos = datos["train_user_items"].get(u, set())
        if vistos:
            puntuaciones[list(vistos)] = -np.inf

        ranking = np.argsort(-puntuaciones)[:k]
        hits = np.array([int(i in relevantes) for i in ranking])
        registros.append({
            "usuario": int(u),
            "interacciones_train": int(interacciones.get(u, 0)),
            f"Precision@{k}": hits.sum() / k,
            f"Recall@{k}": hits.sum() / len(relevantes),
        })

    df = pd.DataFrame(registros)
    if df.empty:
        return df

    mediana = df["interacciones_train"].median()
    df["grupo_actividad"] = np.where(
        df["interacciones_train"] <= mediana, "Baja actividad", "Alta actividad"
    )
    return df


# ============================================================
# 10. EJECUCIÓN COMPLETA (30 SEMILLAS)
# ============================================================

def ejecutar_experimento(n_corridas: int = N_CORRIDAS, ejecutar_busqueda: bool = True):
    inicio = time.time()
    print("=" * 65)
    print("RECOMENDADOR TWO-TOWER BPR")
    print("=" * 65)

    datos = preparar_datos()

    if ejecutar_busqueda:
        buscar_hiperparametros(datos, seed=SEED)

    uf = torch.tensor(datos["user_features"], dtype=torch.float32, device=DEVICE)
    itf = torch.tensor(datos["item_features"], dtype=torch.float32, device=DEVICE)

    vistos_test = {
        u: datos["train_user_items"].get(u, set()) | datos["val_user_items"].get(u, set())
        for u in set(datos["train_user_items"]) | set(datos["val_user_items"])
    }

    resultados = []
    mejor_modelo = None
    mejor_val = -1.0
    mejor_seed = None
    mejor_historial = None
    tiempos = []

    for corrida in range(n_corridas):
        seed = SEED + corrida
        print(f"\n--- CORRIDA {corrida + 1}/{n_corridas} (seed={seed}) ---")
        t0 = time.time()
        model, historial, val_ndcg, epoca = entrenar_una_corrida(datos, seed=seed, verbose=False)
        tiempo_corrida = time.time() - t0
        tiempos.append(tiempo_corrida)

        model.eval()
        with torch.no_grad():
            scores = model.score_all(uf, itf).detach().cpu().numpy()

        metricas = evaluar(scores, datos["test_user_items"], vistos_test, k=TOP_K)
        resultados.append({
            "semilla": seed,
            "mejor_epoca": epoca,
            "tiempo": tiempo_corrida,
            "NDCG_validacion": val_ndcg,
            **metricas,
        })
        print(f"Mejor época: {epoca:2d} | Val NDCG@10: {val_ndcg:.5f} | Test NDCG@10: {metricas['NDCG@10']:.5f}")

        if val_ndcg > mejor_val:
            mejor_val = val_ndcg
            mejor_modelo = copy.deepcopy(model)
            mejor_seed = seed
            mejor_historial = historial

    df = pd.DataFrame(resultados)
    df.to_csv(os.path.join(RESULTADOS_DIR, "resultados_corridas_twotower.csv"), index=False)

    cols_metricas = ["Precision@10", "Recall@10", "NDCG@10", "Cobertura"]
    resumen = df[cols_metricas].agg(["mean", "std", "min", "max"]).T.rename(
        columns={"mean": "Media", "std": "Desviacion_estandar", "min": "Minimo", "max": "Maximo"}
    )
    resumen.to_csv(os.path.join(RESULTADOS_DIR, "resumen_twotower.csv"))

    # Comparación con Popularidad
    scores_pop = scores_popularidad(datos)
    metricas_pop = evaluar(scores_pop, datos["test_user_items"], vistos_test, k=TOP_K)
    metricas_nn = {col: float(df[col].mean()) for col in cols_metricas}
    n_params_nn = contar_parametros(mejor_modelo)

    comparacion = pd.DataFrame([
        {"Modelo": "Popularidad", "Parametros_Entrenables": 0, **metricas_pop},
        {"Modelo": f"Two-Tower BPR (promedio {n_corridas} corridas)", "Parametros_Entrenables": n_params_nn, **metricas_nn},
    ])
    comparacion.to_csv(os.path.join(RESULTADOS_DIR, "comparacion_modelos.csv"), index=False)

    # Cold-Start
    mejor_modelo.eval()
    with torch.no_grad():
        scores_cold = mejor_modelo.score_all(uf, itf, cold=True).detach().cpu().numpy()
        scores_mejor = mejor_modelo.score_all(uf, itf, cold=False).detach().cpu().numpy()

    comparacion_cold = pd.DataFrame([
        {"Modelo": "Two-Tower sin embedding de identidad", **evaluar(scores_cold, datos["test_user_items"], vistos=None)},
        {"Modelo": "Popularidad sin filtrado de vistos", **evaluar(scores_pop, datos["test_user_items"], vistos=None)},
    ])
    comparacion_cold.to_csv(os.path.join(RESULTADOS_DIR, "comparacion_cold_start.csv"), index=False)

    # 5 usuarios con perfiles distintos + historial
    recomendaciones = generar_recomendaciones(scores_mejor, datos, cantidad=5)
    recomendaciones.to_csv(os.path.join(RESULTADOS_DIR, "recomendaciones_5_usuarios.csv"), index=False, encoding="utf-8-sig")

    # Actividad
    actividad = analizar_actividad(scores_mejor, datos)
    actividad.to_csv(os.path.join(RESULTADOS_DIR, "analisis_actividad_usuarios.csv"), index=False)
    if not actividad.empty:
        actividad.groupby("grupo_actividad").agg(
            {"interacciones_train": "mean", "Precision@10": "mean", "Recall@10": "mean"}
        ).reset_index().to_csv(os.path.join(RESULTADOS_DIR, "resumen_actividad_usuarios.csv"), index=False)

    # Guardar checkpoint completo (compatible con negocio.py y app web)
    with torch.no_grad():
        u_idx_t = torch.arange(datos["n_users"], device=DEVICE)
        i_idx_t = torch.arange(datos["n_items"], device=DEVICE)
        all_u_vec = mejor_modelo.encode_user(u_idx_t, uf, cold=False).detach().cpu().numpy()
        all_i_vec = mejor_modelo.encode_item(i_idx_t, itf).detach().cpu().numpy()

    ruta_modelo = os.path.join(MODELOS_DIR, "modelo_twotower_bpr.pt")
    torch.save(
        {
            "state_dict": mejor_modelo.state_dict(),
            "n_users": datos["n_users"],
            "n_items": datos["n_items"],
            "user_feature_dim": uf.shape[1],
            "item_feature_dim": itf.shape[1],
            "emb_dim": EMB_DIM,
            "hidden_dim": HIDDEN_DIM,
            "dropout": DROPOUT,
            "cold_dropout": COLD_DROPOUT,
            "parametros_entrenables": n_params_nn,
            "seed": mejor_seed,
            "best_validation_ndcg": mejor_val,
            "all_scores": scores_mejor,
            "all_u_vec": all_u_vec,
            "all_i_vec": all_i_vec,
        },
        ruta_modelo,
    )

    pd.DataFrame(mejor_historial).to_csv(os.path.join(RESULTADOS_DIR, "historial_entrenamiento.csv"), index=False)

    print("\n" + "=" * 65)
    print(f"RESULTADOS FINALES (Parámetros entrenables Two-Tower: {n_params_nn:,})")
    print("=" * 65)
    print(comparacion.round(5).to_string(index=False))
    print(f"\nTiempo total: {time.time() - inicio:.2f} segundos.")


if __name__ == "__main__":
    ejecutar_experimento(n_corridas=N_CORRIDAS, ejecutar_busqueda=True)