"""Aplicación del Módulo 3: recomendación de destinos de viaje.

Se abre con un solo comando (desde Modulo_3):   streamlit run app_recomendacion.py

Permite:
  - elegir un usuario existente y ver su historial y sus K destinos recomendados,
  - o crear un perfil nuevo eligiendo preferencias de una lista (arranque en frío).
Usa los modelos ya guardados en modelos/ (no reentrena nada).

También puede incluirse como una página de la app integrada de los tres módulos:
    from app_recomendacion import main
    main()
"""
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.preprocessing import OneHotEncoder, StandardScaler

RAIZ = Path(__file__).resolve().parent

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
def tabla_destinos(c, idx, scores, preferencias):
    d = c["dest"].iloc[list(idx)]
    out = pd.DataFrame({
        "Posición": range(1, len(d) + 1),
        "Destino": d["Name"].to_numpy(),
        "Tipo": [ETIQUETAS.get(t, t) for t in d["TipoCanon"]],
        "Estado": d["State"].to_numpy(),
        "Mejor época": d["BestTimeToVisit"].to_numpy(),
        "Puntaje": np.round(np.asarray(scores)[list(idx)], 3),
        "Coincide con preferencias": ["Sí" if t in preferencias else "No" for t in d["TipoCanon"]],
    })
    return out.set_index("Posición")


def tabla_historial(c, u_idx):
    h = c["datos"]["inter"]
    h = h[h["u_idx"] == u_idx].sort_values("Rating", ascending=False)
    d = c["dest"].iloc[h["i_idx"].to_numpy()]
    return pd.DataFrame({
        "Destino": d["Name"].to_numpy(),
        "Tipo": [ETIQUETAS.get(t, t) for t in d["TipoCanon"]],
        "Estado": d["State"].to_numpy(),
        "Calificación": h["Rating"].to_numpy(),
        "Fuente": h["Fuente"].map({"History": "Viaje realizado", "Review": "Reseña"}).to_numpy(),
    }).reset_index(drop=True)


def leer_csv(c, nombre):
    ruta = c["resultados"] / nombre
    return pd.read_csv(ruta) if ruta.exists() else None


def main():
    try:
        st.set_page_config(page_title="Recomendador de destinos", layout="wide")
    except Exception:   # en la app integrada el entry point ya lo configuró
        pass

    c = cargar()
    pref_order, users = c["pref_order"], c["users"]

    st.title("Recomendador de destinos de viaje")
    st.caption("Elige un usuario existente o crea un perfil nuevo con tus preferencias. "
               "Los modelos ya están entrenados: aquí no se reentrena nada.")

    col = st.columns([1, 1, 1])
    modo = col[0].radio("¿Para quién recomendamos?", ["Usuario existente", "Perfil nuevo"],
                        horizontal=True)
    k = col[1].slider("Número de destinos (K)", 1, 20, 10)

    if modo == "Usuario existente":
        etiquetas = {i: f"Usuario {r.UserID} · {r.Name} ({r.Preferences})"
                     for i, r in users.iterrows()}
        u_idx = col[2].selectbox("Usuario", list(etiquetas), format_func=etiquetas.get)
        fila = users.iloc[u_idx]
        prefs = {tipo_canonico(p) for p in str(fila["Preferences"]).split(",")}
        opciones = MODELOS_UI
    else:
        st.subheader("Tu perfil")
        p = st.columns([2, 1, 1, 1])
        prefs = set(p[0].multiselect(
            "Preferencias de viaje (elige una o más)", pref_order,
            default=["Beaches"], format_func=ETIQUETAS.get))
        genero = p[1].selectbox("Género", list(c["codif"][0].categories_[0]))
        adultos = p[2].number_input("Adultos", int(users["NumberOfAdults"].min()),
                                    int(users["NumberOfAdults"].max()), 1)
        ninos = p[3].number_input("Niños", int(users["NumberOfChildren"].min()),
                                  int(users["NumberOfChildren"].max()), 0)
        if not prefs:
            st.info("Elige al menos una preferencia para ver recomendaciones.")
            st.stop()
        opciones = {n: v for n, v in MODELOS_UI.items() if v != "svd"}
        st.caption("El SVD necesita historial del usuario, por eso no está disponible para perfiles nuevos. "
                   "La red usa solo tus preferencias y datos del perfil (arranque en frío).")

    nombre_modelo = st.selectbox("Modelo", list(opciones))
    modelo = opciones[nombre_modelo]

    # --- puntajes y exclusión de lo ya visitado
    if modo == "Usuario existente":
        excluir = c["vistos"].get(u_idx, set())
        scores = {"nn": lambda: c["ckpt"]["all_scores"][u_idx],
                  "svd": lambda: c["svd_scores"][u_idx],
                  "pop": lambda: c["pop"]}[modelo]()
    else:
        excluir = set()
        feats = features_perfil(prefs, genero, adultos, ninos, *c["codif"], pref_order)
        scores = puntajes_perfil_nuevo(c, feats) if modelo == "nn" else c["pop"]

    idx = top_k(scores, excluir, k)

    st.subheader(f"Top {k} destinos recomendados")
    st.dataframe(tabla_destinos(c, idx, scores, prefs), width="stretch")
    st.caption("Se excluyen los destinos que el usuario ya visitó o reseñó. "
               "El puntaje es la similitud entre usuario y destino (no es una probabilidad).")

    if modo == "Usuario existente":
        hist = tabla_historial(c, u_idx)
        st.subheader(f"Historial de {fila['Name']} ({len(hist)} destinos)")
        st.dataframe(hist, width="stretch", hide_index=True)

    with st.expander("¿Qué tan bueno es el modelo? (resultados de prueba)"):
        st.write(f"Red Two-Tower: **{c['ckpt']['parametros_entrenables']:,}** parámetros entrenables. "
                 "Resultados en el conjunto de prueba con 30 semillas distintas:")
        for nombre, titulo in [("resumen_estadistico_30_semillas.csv", "NDCG@10 por modelo (30 semillas)"),
                               ("comparacion_modelos.csv", "Comparación con la referencia")]:
            df = leer_csv(c, nombre)
            if df is not None:
                st.markdown(f"**{titulo}**")
                st.dataframe(df, hide_index=True, width="stretch")


if __name__ == "__main__":
    main()
