"""Aplicación del Módulo 3 para el equipo comercial.

Se abre con un solo comando (desde Modulo_3):   streamlit run app_recomendacion.py

Elige un usuario existente (o crea un perfil nuevo) y ve:
  - los K destinos recomendados, con su puntaje y si coinciden con las preferencias,
  - cuántos destinos distintos tiene la lista y cuántos ya visitados se excluyeron,
  - cómo se calcula la recomendación y el historial del usuario,
  - qué tan bueno es el modelo frente a las referencias y al azar.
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
NDCG_AZAR = 0.00455   # valor esperado de elegir 10 destinos al azar (sección 5.5 del informe)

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


# ---------------------------------------------------------------- interfaz
def main():
    try:
        st.set_page_config(page_title="Recomendador de destinos", layout="wide")
    except Exception:   # en la app integrada el entry point ya lo configuró
        pass

    try:
        c = cargar()
    except FileNotFoundError as e:
        st.error(f"Falta un archivo del Módulo 3: {e.filename}. "
                 "Genere los modelos (carpeta modelos/) antes de abrir la aplicación.")
        st.stop()
    pref_order, users = c["pref_order"], c["users"]

    st.title("Recomendación de destinos de viaje")
    st.caption(f"Red Two-Tower con pérdida BPR · {c['ckpt']['parametros_entrenables']:,} parámetros "
               "entrenables · los modelos ya están entrenados: aquí no se reentrena nada")

    modo = st.radio("¿Para quién recomendamos?", ["Usuario existente", "Perfil nuevo"],
                    horizontal=True)
    col = st.columns([2, 1, 1])

    if modo == "Usuario existente":
        etiquetas = {i: f"Usuario {r.UserID} · {r.Name} ({r.Preferences})"
                     for i, r in users.iterrows()}
        u_idx = col[0].selectbox("Usuario", list(etiquetas), format_func=etiquetas.get)
        fila = users.iloc[u_idx]
        prefs = {tipo_canonico(p) for p in str(fila["Preferences"]).split(",")}
        opciones = MODELOS_UI
    else:
        prefs = set(col[0].multiselect(
            "Preferencias de viaje (elige una o más)", pref_order,
            default=["Beaches"], format_func=ETIQUETAS.get))
        opciones = {n: v for n, v in MODELOS_UI.items() if v != "svd"}

    nombre_modelo = col[1].selectbox("Modelo", list(opciones),
                                     help="Red Two-Tower: usa historial y atributos. SVD: solo historial. "
                                          "Popularidad: la misma lista para todos.")
    modelo = opciones[nombre_modelo]
    k = col[2].slider("Número de destinos (K)", 1, 20, 10,
                      help="Longitud de la lista: 10 es la vista principal y 20 la opción «ver más».")

    if modo == "Perfil nuevo":
        p = st.columns(3)
        genero = p[0].selectbox("Género", list(c["codif"][0].categories_[0]))
        adultos = p[1].number_input("Adultos", int(users["NumberOfAdults"].min()),
                                    int(users["NumberOfAdults"].max()), 1)
        ninos = p[2].number_input("Niños", int(users["NumberOfChildren"].min()),
                                  int(users["NumberOfChildren"].max()), 0)
        st.caption("El SVD necesita historial del usuario, por eso no está disponible para perfiles nuevos. "
                   "La red usa solo las preferencias y los datos del perfil (arranque en frío).")
        if not prefs:
            st.info("Elige al menos una preferencia para ver recomendaciones.")
            st.stop()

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
    scores = np.asarray(scores, dtype=float)

    idx = top_k(scores, excluir, k)
    sel = datos_destinos(c, idx, scores, prefs)

    # 1) destinos recomendados
    quien = f"usuario {fila['UserID']}" if modo == "Usuario existente" else "perfil nuevo"
    st.subheader(f"Top {k} destinos recomendados · {quien}")
    barras = alt.Chart(sel).mark_bar().encode(
        x=alt.X("Puntaje:Q", title="Puntaje (similitud entre usuario y destino)"),
        y=alt.Y("Destino:N", sort=None, title=None),
        color=alt.Color("Coincide:N", scale=alt.Scale(domain=[SI, NO], range=[AZUL, NARANJA]),
                        legend=alt.Legend(orient="top", title=None)),
        tooltip=["Destino:N", "Tipo:N", "Estado:N", "Mejor época:N",
                 alt.Tooltip("Puntaje:Q", format=".3f"), "Coincide:N"])
    st.altair_chart(barras.properties(height=max(120, 28 * len(sel))), width="stretch")
    st.caption("Azul: el tipo de destino coincide con alguna preferencia declarada. "
               "Naranja: no coincide. El puntaje no es una probabilidad.")

    m = st.columns(3)
    m[0].metric("Coinciden con las preferencias", f"{int((sel['Coincide'] == SI).sum())} de {len(sel)}",
                help="Destinos de la lista cuyo tipo está entre las preferencias declaradas.")
    m[1].metric("Destinos distintos en la lista", f"{sel['Nombre'].nunique()} de {len(sel)}",
                help="Si es muy bajo, la lista repite el mismo destino. El conjunto de datos tiene "
                     "solo 5 destinos distintos, copiados 200 veces cada uno.")
    m[2].metric("Ya visitados (excluidos)", f"{len(excluir):,}",
                help="Destinos que el usuario ya visitó o reseñó; no se le vuelven a recomendar.")
    with st.expander("Ver la tabla de destinos"):
        st.dataframe(sel.drop(columns=["Destino", "Nombre"]).set_index("Posición"), width="stretch")

    # 2) cómo se calcula y de dónde sale
    st.subheader("Cómo se calcula")
    if modelo == "nn" and modo == "Usuario existente":
        texto = ("la red convierte el historial y los atributos del usuario (preferencias, género, adultos y "
                 "niños) y los atributos de cada destino en dos vectores; el puntaje es su similitud.")
    elif modelo == "nn":
        texto = ("como el perfil no tiene historial, el embedding de identidad se pone en cero y la red "
                 "puntúa solo con las preferencias, el género y la composición del grupo (arranque en frío).")
    elif modelo == "svd":
        texto = ("factorización de la matriz usuario-destino con las calificaciones de entrenamiento; "
                 "usa solo el historial, por eso no sirve para usuarios nuevos.")
    else:
        texto = ("el puntaje de cada destino es su número de interacciones positivas en entrenamiento; "
                 "es el mismo para todos los usuarios.")
    st.caption(f"{nombre_modelo}: {texto} Se excluyen los destinos que el usuario ya visitó o reseñó.")

    if modo == "Usuario existente":
        hist = tabla_historial(c, u_idx)
        st.markdown(f"**Historial del usuario {fila['UserID']} ({len(hist)} destinos)**")
        st.dataframe(hist, width="stretch", hide_index=True)

    # 3) qué tan bueno es el modelo
    st.subheader("Qué tan bueno es el modelo")
    st.caption("Resultados en el conjunto de prueba con 30 semillas distintas. Elegir 10 destinos al azar "
               "daría un NDCG@10 de 0.00455; con estos datos ningún modelo se distingue de ese valor de "
               "forma significativa (informe, sección 5.7).")
    r = st.columns(2)
    r[0].metric("Parámetros entrenables de la red", f"{c['ckpt']['parametros_entrenables']:,}")
    r[1].metric("NDCG@10 de elegir al azar", f"{NDCG_AZAR:.5f}",
                help="Valor esperado de un recomendador aleatorio entre los destinos no vistos.")
    for nombre, titulo in [("resumen_estadistico_30_semillas.csv", "NDCG@10 por modelo (30 semillas)"),
                           ("comparacion_modelos.csv", "Comparación con la referencia")]:
        df = leer_csv(c, nombre)
        if df is not None:
            st.markdown(f"**{titulo}**")
            st.dataframe(df, hide_index=True, width="stretch")


if __name__ == "__main__":
    main()
