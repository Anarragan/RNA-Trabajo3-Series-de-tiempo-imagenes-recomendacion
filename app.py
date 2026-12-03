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
  - Instalar las dependencias de los tres módulos (requirements.txt de cada carpeta).
  - Rellenar en ENLACES el reporte técnico y el video promocional.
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
    "📄 Reporte técnico": "https://anarragan.github.io/RNA-Informe-blog/blog-3/index.html",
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


def cargar_modulo(carpeta: str, modulo: str, funcion: str = "main") -> None:
    """Carga la app de un módulo y la dibuja dentro de la app integrada.

    Maneja las dos formas en que están escritos los módulos:
      - con `main()` (M2, M3): se importa y se llama a main().
      - sin main(), dibujando al importarse (M1): el propio import dibuja la interfaz.
    Neutraliza `st.set_page_config` mientras tanto (la app integrada ya lo llamó una vez)
    y fuerza una recarga limpia en cada interacción, entrando a la carpeta del módulo.
    """
    carpeta_abs = str(RAIZ / carpeta)
    cwd_previo = os.getcwd()
    set_page_config_real = st.set_page_config
    sys.path.insert(0, carpeta_abs)
    try:
        os.chdir(carpeta_abs)
        st.set_page_config = lambda *a, **k: None  # evita el choque "solo una vez"
        # recarga limpia: quita este módulo y sus ayudantes (evita estado viejo y colisiones)
        for nombre, m in list(sys.modules.items()):
            archivo = getattr(m, "__file__", "") or ""
            if archivo.startswith(carpeta_abs):
                del sys.modules[nombre]
        mod = importlib.import_module(modulo)        # para M1, esto ya dibuja la interfaz
        fn = getattr(mod, funcion, None)
        if callable(fn):                             # para M2 y M3
            fn()
    except Exception as e:
        st.error(f"No se pudo cargar {carpeta}: {type(e).__name__}: {e}")
        st.caption("Revisa las dependencias (`requirements.txt` de cada módulo) y que estén sus modelos guardados.")
    finally:
        st.set_page_config = set_page_config_real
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
