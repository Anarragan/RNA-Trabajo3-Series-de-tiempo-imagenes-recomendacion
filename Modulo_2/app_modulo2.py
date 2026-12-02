"""Aplicación del Módulo 2 para el equipo de seguridad vial.

Se abre con un solo comando (desde Modulo_2):   streamlit run app_modulo2.py

Sube una imagen del conductor y ve:
  - la clase de conducta predicha,
  - la probabilidad de cada una de las 5 clases,
  - la decisión de alerta según el umbral elegido (con alerta = distracción),
  - el mapa Grad-CAM, que muestra en qué mira el modelo.
Usa el modelo ya guardado en resultados/ (no reentrena nada).

También puede incluirse como una página de la app integrada de los tres módulos:
    from app_modulo2 import main
    main()
"""
import base64
import io
from pathlib import Path

import pandas as pd
import streamlit as st
from PIL import Image

RAIZ = Path(__file__).resolve().parent
AZUL, NARANJA, ROJO, VERDE = "#2a78d6", "#eb6834", "#d1495b", "#1a9c6b"

# Clases "con alerta" (distracción). Debe coincidir con gradcam.py / el informe.
CLASES_ALERTA = {"other_activities", "talking_phone", "texting_phone"}
ETIQUETAS = {
    "safe_driving": "Conducción segura",
    "turning": "Girando",
    "talking_phone": "Hablando por teléfono",
    "texting_phone": "Escribiendo en el teléfono",
    "other_activities": "Otra actividad",
}


def _buscar_pesos() -> Path | None:
    """Localiza el .pt del modelo final, aquí o en subcarpetas."""
    for patron in ("resultados/m2_resnet18_modelo_s42.pt", "**/m2_resnet18_modelo_s42.pt",
                   "**/m2_resnet18*modelo*.pt", "**/*modelo*.pt"):
        p = next(RAIZ.glob(patron), None) if "*" in patron else (RAIZ / patron)
        if p is not None and p.exists():
            return p
    return None


@st.cache_resource(show_spinner="Cargando el modelo…")
def cargar_predictor(ruta_pesos: str):
    """Carga el modelo una sola vez (Predictor vive en gradcam.py)."""
    from gradcam import Predictor
    return Predictor(ruta_pesos, device="cpu")  # la app corre en CPU


def _barras_probabilidades(probs: dict) -> pd.DataFrame:
    df = pd.DataFrame({
        "Clase": [ETIQUETAS.get(c, c) for c in probs],
        "Probabilidad": list(probs.values()),
        "Tipo": ["Con alerta" if c in CLASES_ALERTA else "Sin alerta" for c in probs],
    })
    return df.sort_values("Probabilidad", ascending=False)


def main():
    st.title("🚗 Módulo 2 · Detección de conducción distractiva")
    st.caption(
        "Sube una foto del conductor y el modelo decide si está distraído y por qué. "
        "Pensado para una alerta en cabina: **no detectar una distracción es el error grave; "
        "una falsa alarma solo molesta.**"
    )

    pesos = _buscar_pesos()
    if pesos is None:
        st.error(
            "No encuentro el modelo `m2_resnet18_modelo_s42.pt`. "
            "Debe estar en `resultados/` (o en una subcarpeta). "
            "Genéralo con `entrenar.py --guardar-pesos`."
        )
        return

    with st.sidebar:
        st.header("Ajustes")
        umbral = st.slider(
            "Umbral de alerta", min_value=0.05, max_value=0.95, value=0.82, step=0.01,
            help="P(distracción) a partir de la cual se dispara la alerta. "
                 "0,82 es el valor elegido en validación en el informe (detecta ≥95 % de distracciones).",
        )
        st.markdown("**Con alerta:** otra actividad, hablando o escribiendo en el teléfono.")
        st.markdown("**Sin alerta:** conducción segura, girando.")
        st.divider()
        st.caption(f"Modelo: `{pesos.name}` (ResNet18 con ajuste fino, en CPU).")

    try:
        predictor = cargar_predictor(str(pesos))
    except Exception as e:  # torch/torchvision faltante o pesos incompatibles
        st.error(f"No pude cargar el modelo: {e}\n\n¿Instalaste `torch` y `torchvision`?")
        return

    archivo = st.file_uploader(
        "Imagen del conductor", type=["jpg", "jpeg", "png", "bmp", "webp"],
        help="Una foto de la cabina con el conductor visible.",
    )
    if archivo is None:
        st.info("⬆️ Sube una imagen para empezar.")
        return

    imagen = Image.open(archivo).convert("RGB")
    with st.spinner("Analizando…"):
        r = predictor.predecir(imagen, con_gradcam=True, umbral_alerta=umbral)

    # --- Resultado principal ---
    col_img, col_cam = st.columns(2)
    with col_img:
        st.image(imagen, caption="Imagen original", use_container_width=True)
    with col_cam:
        heat = Image.open(io.BytesIO(base64.b64decode(r["gradcam_png_base64"])))
        st.image(heat, caption="Grad-CAM: en rojo, lo que más mira el modelo", use_container_width=True)

    clase = r["clase"]
    es_alerta = r["alerta"]
    if es_alerta:
        st.error(f"### ⚠️ ALERTA — {ETIQUETAS.get(clase, clase)}")
    else:
        st.success(f"### ✅ Sin alerta — {ETIQUETAS.get(clase, clase)}")

    c1, c2, c3 = st.columns(3)
    c1.metric("Clase predicha", ETIQUETAS.get(clase, clase))
    c2.metric("Probabilidad de distracción", f"{r['prob_alerta']*100:.1f} %")
    c3.metric("Umbral de alerta", f"{umbral*100:.0f} %")

    # --- Probabilidades por clase ---
    st.subheader("Probabilidad por clase")
    df = _barras_probabilidades(r["probabilidades"])
    try:
        import altair as alt
        grafico = (
            alt.Chart(df)
            .mark_bar()
            .encode(
                x=alt.X("Probabilidad:Q", axis=alt.Axis(format="%"), scale=alt.Scale(domain=[0, 1])),
                y=alt.Y("Clase:N", sort="-x"),
                color=alt.Color("Tipo:N", scale=alt.Scale(
                    domain=["Con alerta", "Sin alerta"], range=[ROJO, AZUL]), legend=alt.Legend(title=None)),
                tooltip=["Clase", alt.Tooltip("Probabilidad:Q", format=".1%"), "Tipo"],
            )
            .properties(height=220)
        )
        st.altair_chart(grafico, use_container_width=True)
    except Exception:  # si no está altair, tabla simple
        st.dataframe(df.assign(Probabilidad=(df["Probabilidad"] * 100).round(1)), hide_index=True)

    st.caption(
        "El modelo mira la postura, las manos y el volante (Grad-CAM); su punto débil es no "
        "localizar bien el teléfono, por lo que a veces confunde *hablar por teléfono* con *otra actividad*."
    )


if __name__ == "__main__":
    st.set_page_config(page_title="Conducción distractiva", page_icon="🚗", layout="wide")
    main()
