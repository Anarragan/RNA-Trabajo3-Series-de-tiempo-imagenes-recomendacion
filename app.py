"""App web integrada de los tres módulos (Trabajo 3).

Se levanta con un solo comando, desde la raíz del repositorio:
    streamlit run app.py

Reúne como páginas:
  - Módulo 1: pronóstico de demanda y planeación de la operación.
  - Módulo 2: clasificación de conducción distractiva (imágenes).
  - Módulo 3: recomendación de destinos de viaje.
Usa los modelos ya guardados en cada carpeta; no reentrena nada.

PUBLICACIÓN (requisito del enunciado): subir el repo a GitHub y desplegar en
Streamlit Community Cloud (https://share.streamlit.io) apuntando a app.py. El link
que genera es el que se entrega.

PENDIENTE DEL GRUPO (ver APP_INTEGRADA.md):
  - Módulo 1: envolver el cuerpo de Modulo_1/app.py en una función main() (hoy corre al importarse).
  - Rellenar los enlaces de ENLACES (reporte y videos).
"""
import importlib
import os
import sys
from pathlib import Path

import streamlit as st

RAIZ = Path(__file__).resolve().parent
st.set_page_config(page_title="Sistema integrado de transporte", page_icon="🚌", layout="wide")

# Enlaces que pide el enunciado (reemplazar '#' por las URLs reales antes de la entrega).
ENLACES = {
    "📄 Reporte técnico": "#",
    "🎬 Video promocional": "#",
}

# Video de cada módulo (contribución individual).
VIDEOS = {
    "Modulo_1": "https://youtu.be/CjiT1-1_xfk",
    "Modulo_2": "https://youtu.be/ClQYEjcDpuQ",
    "Modulo_3": "https://youtu.be/loO5NAjnxWA",
}

# Cada módulo: carpeta, archivo de su app (sin .py) y la función que la dibuja.
MODULOS = {
    "1 · Demanda y operación": ("Modulo_1", "app", "main"),
    "2 · Conducción distractiva": ("Modulo_2", "app_modulo2", "main"),
    "3 · Recomendación de destinos": ("Modulo_3", "app_recomendacion", "main"),
}


def cargar_modulo(carpeta: str, modulo: str, funcion: str) -> None:
    """Carga la app de un módulo y la dibuja, aislando su carpeta en sys.path y el cwd.

    Los módulos usan rutas relativas a su propia carpeta, así que entramos en ella
    mientras se dibuja y la restauramos después.
    """
    carpeta_abs = str(RAIZ / carpeta)
    cwd_previo = os.getcwd()
    sys.path.insert(0, carpeta_abs)
    try:
        os.chdir(carpeta_abs)
        mod = importlib.import_module(modulo)
        importlib.reload(mod)           # por si se editó entre recargas
        if not hasattr(mod, funcion):
            st.error(
                f"`{carpeta}/{modulo}.py` no tiene una función `{funcion}()`. "
                "El Módulo 1 necesita envolver su app en `def main():` (ver APP_INTEGRADA.md)."
            )
            return
        getattr(mod, funcion)()
    except Exception as e:
        st.error(f"No se pudo cargar {carpeta}: {e}")
        st.caption("Revisa que el módulo tenga sus modelos guardados y sus dependencias instaladas.")
    finally:
        os.chdir(cwd_previo)
        if carpeta_abs in sys.path:
            sys.path.remove(carpeta_abs)


def pagina_inicio() -> None:
    st.title("🚌 Sistema inteligente para una empresa de transporte")
    st.markdown(
        "Tres problemas resueltos con redes neuronales e integrados en una sola herramienta: "
        "**saber cuántos viajarán**, **detectar conductores distraídos** y **recomendar destinos**. "
        "Cada módulo compara su red con un modelo de referencia bajo condiciones equivalentes."
    )

    st.subheader("Enlaces")
    cols = st.columns(len(ENLACES))
    for col, (texto, url) in zip(cols, ENLACES.items()):
        with col:
            if url and url != "#":
                st.link_button(texto, url, use_container_width=True)
            else:
                st.button(texto + "  (pendiente)", disabled=True, use_container_width=True)

    st.divider()
    st.subheader("Los tres módulos")
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown("### 1 · Demanda y operación")
        st.markdown(
            "Pronostica los pasajeros por ruta a 30 días y dimensiona la flota y los conductores. "
            "Elige una ruta y mueve la ocupación objetivo y el cuantil de planeación."
        )
        st.link_button("🎥 Ver video", VIDEOS["Modulo_1"], use_container_width=True)
    with c2:
        st.markdown("### 2 · Conducción distractiva")
        st.markdown(
            "Sube una foto del conductor y obtén la clase, la probabilidad de cada una, la decisión "
            "de alerta según el umbral y el mapa Grad-CAM. ResNet18 ajuste fino: **0,90** de exactitud."
        )
        st.link_button("🎥 Ver video", VIDEOS["Modulo_2"], use_container_width=True)
    with c3:
        st.markdown("### 3 · Recomendación de destinos")
        st.markdown(
            "Elige un usuario o crea un perfil y ve sus K destinos recomendados con su historial. "
            "Red Two-Tower (BPR) frente a SVD y popularidad."
        )
        st.link_button("🎥 Ver video", VIDEOS["Modulo_3"], use_container_width=True)

    st.divider()
    st.info("Elige un módulo en la barra lateral para usarlo. Todos corren con modelos ya entrenados; ninguno reentrena.")


def main() -> None:
    st.sidebar.title("Navegación")
    opciones = ["🏠 Inicio", *MODULOS.keys()]
    seleccion = st.sidebar.radio("Ir a", opciones, label_visibility="collapsed")
    st.sidebar.divider()
    st.sidebar.caption("Trabajo 3 · Redes neuronales y algoritmos bioinspirados")

    if seleccion == "🏠 Inicio":
        pagina_inicio()
    else:
        carpeta, modulo, funcion = MODULOS[seleccion]
        cargar_modulo(carpeta, modulo, funcion)


if __name__ == "__main__":
    main()
