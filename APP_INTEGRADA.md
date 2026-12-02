# App web integrada — guía del grupo

La app (`app.py`, en la raíz) reúne los tres módulos como páginas y se levanta con un solo comando.
Usa los modelos ya guardados en cada carpeta; no reentrena nada.

## Correr en local

```bash
# desde la raíz del repositorio, con el entorno de Python 3.12
pip install -r requirements.txt          # entorno de M1 y M3
pip install -r Modulo_2/requirements.txt # añade torch, torchvision, Pillow (los usa M2)
streamlit run app.py
```

Abre `http://localhost:8501`. En la barra lateral se elige el módulo.

## Pendientes antes de la entrega

1. **Módulo 1 — envolver la app en `main()`.** Hoy `Modulo_1/app.py` dibuja la interfaz al importarse
   y llama a `st.set_page_config` por su cuenta, lo que choca con la app integrada. Hay que mover su
   cuerpo a una función `main()` y dejar el `set_page_config` solo para cuando se corra suelto:

   ```python
   # al inicio de Modulo_1/app.py, quita el st.set_page_config(...) de nivel de módulo
   def main():
       # ... aquí va TODO el código que antes estaba suelto (los st.title, columnas, etc.) ...
       ...

   if __name__ == "__main__":
       st.set_page_config(page_title="Pronóstico y flota", layout="wide")
       main()
   ```

   Los módulos 2 (`app_modulo2.py`) y 3 (`app_recomendacion.py`) ya tienen `main()`, así que no se tocan.

2. **Enlaces.** En `app.py`, en el diccionario `ENLACES`, reemplazar los `"#"` por las URLs reales del
   **reporte técnico**, el **video promocional** y los **videos individuales**.

3. **Probar cada página.** La app carga un módulo a la vez, entrando en su carpeta. Si algún módulo usa
   un nombre de archivo que también existe en otro (`config.py`, `main.py`), y falla al abrirlo **después**
   de otro módulo, es una colisión de nombres: recargar la página (o reiniciar Streamlit) lo resuelve;
   si persiste, renombrar el helper en conflicto. Probar los tres en un clon limpio antes de la sustentación.

## Publicar (requisito del enunciado: link requerido)

1. Subir el repositorio a GitHub (ya está).
2. Entrar a [Streamlit Community Cloud](https://share.streamlit.io) con la cuenta de GitHub.
3. **New app** → elegir el repositorio y la rama, y en *Main file path* poner `app.py`.
4. En *Advanced settings* fijar **Python 3.12** y, si hace falta, un `requirements.txt` de la raíz que
   incluya también `torch`, `torchvision` y `Pillow` (o combinar los dos requirements).
5. Desplegar. La URL que genera (`https://<algo>.streamlit.app`) es el **link que se entrega**.

> Nota: el modelo de M2 (`.pt`, 45 MB) y los de M1/M3 están en el repo, así que el despliegue no
> necesita datos externos ni reentrenar. Los datos crudos de imágenes no hacen falta para la app
> (solo para reentrenar).
