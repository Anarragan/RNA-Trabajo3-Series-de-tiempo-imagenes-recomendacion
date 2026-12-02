# Módulo 2 — Clasificación de conducción distractiva (imágenes)

Trabajo 3 de Redes Neuronales. Clasifica imágenes del conductor en 5 clases:
`other_activities`, `safe_driving`, `talking_phone`, `texting_phone`, `turning`.

## Datos

- **Fuente:** *Multi-Class Driver Behavior Image Dataset* (Afridi et al., 2024), Mendeley Data
  DOI [10.17632/mzb4b6dff3.1](https://data.mendeley.com/datasets/mzb4b6dff3/1), descrito en *Data in Brief*
  DOI [10.1016/j.dib.2025.111529](https://pmc.ncbi.nlm.nih.gov/articles/PMC12019831).
- **Contenido:** 7.276 imágenes válidas, 5 clases, tomadas con dos teléfonos en Dhaka (Bangladesh), oct. 2024.
- **Copia procesada usada en Kaggle** (imágenes a 160 px en `train/val/test.npz`):
  dataset de Kaggle `samuelbysamuelortiz/datos-rna-trabajo3-modulo2`.

**Reproducibilidad (importante).** Las imágenes crudas (`datos_crudos/`) y la caché (`cache/`) **no se
versionan** por tamaño (el `.npz` de entrenamiento pesa ~385 MB). Lo que **sí** está en el repo son los
modelos (`resultados/*.pt`) y las predicciones (`resultados/predicciones/*.npz`). Por eso:

- **En un clon limpio, sin descargar nada,** corre la demo y regenera las figuras de análisis:
  `python main.py --modo demo` (boxplots, curvas, matriz y política de alertas, < 1 min, sin GPU).
- **Para reentrenar o regenerar las figuras con imágenes** (montaje y Grad-CAM), descarga el dataset de
  Mendeley/Kaggle en `datos_crudos/<clase>/` y corre los pasos de abajo.

## Cómo correr (un solo comando)

Todos los hiperparámetros están en `config.yaml`. Se cambian ahí o al vuelo con `--set`, sin editar código:

```bash
python main.py --modo app                                  # app web: imagen -> clase, alerta y Grad-CAM
python main.py --modo demo                                 # figuras desde lo guardado (clon limpio)
python main.py --modo demo --set alertas.umbral=0.5        # cambia la política de alerta y re-evalúa
python main.py --modo completo --pasos auditoria particion cache
python main.py --modo completo --pasos busqueda            # búsqueda de hiperparámetros (en validación)
python main.py --modo completo --pasos resnet              # 30 semillas ResNet18 (ajuste fino)
python main.py --modo completo --pasos cnn                 # 30 semillas CNN desde cero
python main.py --modo completo --pasos final               # modelo final -> .pt y predicciones
python main.py --modo completo --pasos analisis gradcam    # figuras e interpretabilidad
```

Cambiar un hiperparámetro para la sustentación en vivo:
`python main.py --modo completo --pasos resnet --set resnet.epocas=5 --set resnet.lr=0.0003`

### Scripts (los invoca `main.py`, también se pueden correr sueltos)

| Script | Qué hace |
|---|---|
| `auditoria_datos.py` | Inventario, análisis descriptivo y detección de casi-duplicados (dHash). |
| `particion_sin_fuga.py` | Partición train/val/test por grupos de imágenes similares (sin fuga). |
| `cache_imagenes.py` | Redimensiona las imágenes una vez a `.npz`. |
| `baseline_logistica.py` | Referencia: red preentrenada congelada + regresión logística. |
| `buscar_hiperparametros.py` | Búsqueda pequeña en validación (lr, dropout…) con presupuesto registrado. |
| `entrenar.py` | CNN desde cero **(a)** o preentrenada con ajuste fino **(b)**. |
| `correr_semillas.py` | Repite `entrenar.py` con 30 semillas; resume media/desv/mejor/peor. |
| `analizar.py` | Boxplots, curvas, matriz de confusión, 10 aciertos/10 errores y política de alertas. |
| `gradcam.py` | Grad-CAM y función `Predictor.predecir()` para la app web. |
| `app_modulo2.py` | Página Streamlit del módulo (subir imagen → clase, probabilidades, alerta y Grad-CAM). |

## Resultados (30 semillas, test)

| Modelo | Exactitud | F1 macro | Parámetros |
|---|---|---|---|
| Referencia (logística sobre ResNet18) | 0,585 | 0,559 | 2.565 |
| **ResNet18 ajuste fino** | **0,896 ± 0,017** | **0,894 ± 0,017** | 11,2 M |
| CNN desde cero | 0,613 ± 0,209 | 0,582 ± 0,230 | 390.181 |

**Política de alertas** (con alerta = `other_activities` + `talking_phone` + `texting_phone`;
umbral 0,82 elegido en validación): en test, **40 falsas alarmas** y **67 distracciones no
detectadas** por cada 1.000 imágenes.

## Notas y limitaciones
- La CNN desde cero es bimodal: cerca de la mitad de las semillas se cortan en las primeras
  épocas (criterio de parada sobre una pérdida de validación inestable); ver `figuras/m2_curvas_cnn_scratch.png`.
- En los tres modelos, validación supera a test ~5 puntos: la partición por dHash (Hamming ≤3)
  podría no separar todos los casi-duplicados. Verificación con embeddings pendiente.
- Varios de los "errores" más seguros corresponden a etiquetas dudosas (misma escena repetida),
  lo que sugiere ruido de etiquetado en el dataset.

El informe técnico del módulo está en [`informe_modulo2.md`](informe_modulo2.md).
