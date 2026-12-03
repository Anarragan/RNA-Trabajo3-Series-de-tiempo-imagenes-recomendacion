"""Aplicación del Módulo 3 para el equipo comercial.

Se abre con un solo comando (desde Modulo_3):   streamlit run app_recomendacion.py

Elige un usuario existente (o crea un perfil nuevo) y ve:
- los K destinos recomendados, con su puntaje y si coinciden con las preferencias,
- cuántos destinos distintos tiene la lista y cuántos ya visitados se excluyeron,
- cómo se calcula la recomendación y el historial del usuario,
- qué tan bueno es el modelo frente a las referencias (30 semillas y semilla 42).
Usa los modelos ya guardados en modelos/ (no reentrena nada).

También puede incluirse como una página de la app integrada de los tres módulos:
    from app_recomendacion import main
    main()
"""
import sys
from pathlib import Path

import altair as alt
import joblib
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.preprocessing import OneHotEncoder, StandardScaler

RAIZ = Path(__file__).resolve().parent

AZUL, NARANJA = "#2a78d6", "#eb6834"
SI, NO = "Coincide con las preferencias", "No coincide"

# Etiquetas en español de las categorías canónicas (orden de preprocesamiento.PREF_ORDER)
ETIQUETAS = {"Adventure": "Aventura", "Beaches": "Playas", "City": "Ciudad",
             "Historical": "Histórico", "Nature": "Naturaleza"}
MODELOS_UI = {"Red neuronal Two-Tower (BPR)": "nn",
              "SVD (filtrado colaborativo)": "svd",
              "Popularidad (referencia)": "pop"}


# ------------------------------------------------------------ lógica (sin interfaz)
def tipo_canonico(valor):
    """El dataset trae 'Beach'; el preprocesamiento lo unifica como 'Beaches'."""
    v = str(valor).strip()
    return "Beaches" if v == "Beach" else v


def ajustar_codificadores(users):
    """Mismos codificadores que preprocesamiento.preprocesar_features (ajustados con los mismos datos)."""
    oh = OneHotEncoder(sparse_output=False).fit(users[["Gender"]])
    sc = StandardScaler().fit(users[["NumberOfAdults", "NumberOfChildren"]])
    return oh, sc


def features_perfil(preferencias, genero, adultos, ninos, oh, sc, pref_order):
    """Vector de atributos de un usuario, con el mismo orden de columnas que el entrenamiento."""
    pref = np.array([[1.0 if c in preferencias else 0.0 for c in pref_order]], dtype=np.float32)
    gen = oh.transform(pd.DataFrame({"Gender": [genero]}))
    num = sc.transform(pd.DataFrame({"NumberOfAdults": [adultos], "NumberOfChildren": [ninos]}))
    fam = np.array([[1.0 if ninos > 0 else 0.0]], dtype=np.float32)
    return np.hstack([pref, gen, num, fam]).astype(np.float32)


def top_k(scores, excluir, k):
    """Índices de los k destinos con mayor puntaje, sin los ya visitados."""
    s = np.asarray(scores, dtype=float).copy()
    if excluir:
        s[list(excluir)] = -np.inf
    return np.argsort(-s)[:k]


# ------------------------------------------------------------ carga (cacheada)
@st.cache_resource(show_spinner="Cargando modelos guardados...")
def cargar():
    import torch

    # evita choques de nombres (config, etc.) si la app integrada ya importó otro módulo igual
    if str(RAIZ) not in sys.path:
        sys.path.insert(0, str(RAIZ))
    for nombre in ("config", "preparacion_datos", "preprocesamiento", "red_neuronal"):
        m = sys.modules.get(nombre)
        archivo = getattr(m, "__file__", None)
        if m is not None and (archivo is None or Path(archivo).resolve().parent != RAIZ):
            del sys.modules[nombre]
    from config import MODELOS_DIR, RESULTADOS_DIR
    from preparacion_datos import cargar_y_particionar
    from preprocesamiento import PREF_ORDER, preprocesar_features
    from red_neuronal import TwoTowerBPR

    datos = cargar_y_particionar()
    prep = preprocesar_features(datos)

    ckpt = torch.load(MODELOS_DIR / "modelo_twotower_bpr.pt", map_location="cpu", weights_only=False)
    red = TwoTowerBPR(ckpt["n_users"], ckpt["n_items"], ckpt["user_feature_dim"],
                      ckpt["item_feature_dim"], emb_dim=ckpt["emb_dim"],
                      hidden_dim=ckpt["hidden_dim"], dropout=ckpt["dropout"],
                      cold_dropout=ckpt["cold_dropout"])
    red.load_state_dict(ckpt["state_dict"])
    red.eval()

    svd = joblib.load(MODELOS_DIR / "modelo_svd.joblib")
    pop = np.asarray(joblib.load(MODELOS_DIR / "popularidad_scores.joblib"), dtype=float)

    users, dest = datos["users"], datos["dest"]
    dest = dest.assign(TipoCanon=dest["Type"].map(tipo_canonico))
    vistos = datos["inter"].groupby("u_idx")["i_idx"].apply(set).to_dict()
    return {
        "datos": datos, "users": users, "dest": dest, "pref_order": list(PREF_ORDER),
        "vistos": vistos, "ckpt": ckpt, "red": red, "svd_scores": svd["scores_matrix"],
        "pop": pop, "codif": ajustar_codificadores(users), "resultados": RESULTADOS_DIR,
        "user_features": prep["user_features"],
    }


def puntajes_perfil_nuevo(c, feats):
    """Puntajes de la red para un perfil sin historial: embedding de identidad en cero (cold-start)."""
    import torch
    with torch.no_grad():
        u = c["red"].encode_user(torch.zeros(1, dtype=torch.long),
                                 torch.tensor(feats, dtype=torch.float32), cold=True)
    return (u.numpy() @ c["ckpt"]["all_i_vec"].T)[0]


# ------------------------------------------------------------ presentación
def datos_destinos(c, idx, scores, preferencias):
    """Destinos recomendados en el orden del ranking, listos para graficar y mostrar."""
    d = c["dest"].iloc[list(idx)]
    pos = list(range(1, len(d) + 1))
    tipos = d["TipoCanon"].tolist()
    return pd.DataFrame({
        "Posición": pos,
        "Destino": [f"{i}. {n}" for i, n in zip(pos, d["Name"])],
        "Nombre": d["Name"].to_numpy(),
        "Tipo": [ETIQUETAS.get(t, t) for t in tipos],
        "Estado": d["State"].to_numpy(),
        "Mejor época": d["BestTimeToVisit"].to_numpy(),
        "Puntaje": np.round(scores[list(idx)], 3),
        "Coincide": [SI if t in preferencias else NO for t in tipos],
    })


def tabla_historial(c, u_idx):
    h = c["datos"]["inter"]
    h = h[h["u_idx"] == u_idx].sort_values("Rating", ascending=False)
    d = c["dest"].iloc[h["i_idx"].to_numpy()]
    return pd.DataFrame
