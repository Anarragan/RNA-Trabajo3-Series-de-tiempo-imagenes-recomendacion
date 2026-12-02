# Módulo 2 — Clasificación de conducción distractiva (imágenes)

Trabajo 3 de Redes Neuronales. Clasifica imágenes del conductor en 5 clases:
`other_activities`, `safe_driving`, `talking_phone`, `texting_phone`, `turning`.

## Flujo de trabajo (orden de ejecución)

| Paso | Script | Qué hace |
|---|---|---|
| 1 | `auditoria_datos.py` | Inventario, análisis descriptivo y detección de casi-duplicados (dHash). |
| 2 | `particion_sin_fuga.py` | Partición train/val/test por grupos de imágenes similares (sin fuga). |
| 3 | `cache_imagenes.py` | Redimensiona las imágenes una sola vez a `.npz` (acelera el entrenamiento). |
| 4 | `baseline_logistica.py` | Referencia: red preentrenada congelada + regresión logística. |
| 5 | `entrenar.py` | Entrena la CNN desde cero **(a)** o una red preentrenada con ajuste fino **(b)**. |
| 6 | `correr_semillas.py` | Repite `entrenar.py` con 30 semillas y presupuesto de tiempo; resume media/desv/mejor/peor. |
| 7 | `analizar.py` | Figuras: boxplots, curvas, matriz de confusión, 10 aciertos/10 errores y política de alertas. |
| 8 | `gradcam.py` | Grad-CAM (¿mira al conductor o al fondo?) y función `Predictor.predecir()` para la app web. |

## Reproducir

```bash
python cache_imagenes.py --datos datos_crudos --img-size 160
python correr_semillas.py --modelo resnet18 --etiqueta final --semillas 30 --presupuesto-min 60 \
    --salida resultados -- --cache cache --img-size 160 --epocas 12 --congelar-epocas 2 --aug --paciencia 4
python correr_semillas.py --modelo cnn_scratch --etiqueta final --semillas 30 --presupuesto-min 35 \
    --salida resultados -- --cache cache --img-size 160 --epocas 40 --aug --paciencia 8
python entrenar.py --modelo resnet18 --etiqueta modelo --semilla 42 --guardar-pesos \
    --salida resultados --cache cache --img-size 160 --epocas 12 --congelar-epocas 2 --aug
python analizar.py --pred resultados/predicciones/m2_resnet18_modelo_s42.npz --datos datos_crudos --salida figuras
python gradcam.py --pesos resultados/m2_resnet18_modelo_s42.pt \
    --pred resultados/predicciones/m2_resnet18_modelo_s42.npz --datos datos_crudos --salida figuras
```

Demo rápida (< 2 min): añadir `--demo` a `entrenar.py`.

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

Datos crudos y caché no se versionan (ver `.gitignore`).
