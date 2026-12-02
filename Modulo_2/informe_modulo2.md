# Módulo 2 — Clasificación de conducción distractiva

**Trabajo 3 · Redes neuronales y algoritmos bioinspirados**
Dataset: *Multi-Class Driver Behavior Image Dataset* (Afridi et al., 2024), Mendeley Data DOI [10.17632/mzb4b6dff3.1](https://data.mendeley.com/datasets/mzb4b6dff3/1), descrito en *Data in Brief* DOI [10.1016/j.dib.2025.111529](https://pmc.ncbi.nlm.nih.gov/articles/PMC12019831).

> Nota de reproducibilidad: todas las cifras de este informe se generan con los scripts del repositorio (`auditoria_datos.py`, `particion_sin_fuga.py`, `baseline_logistica.py`, `entrenar.py`, `correr_semillas.py`, `analizar.py`, `gradcam.py`). Las figuras citadas están en `figuras/`.

---

## 1. Caso de uso

La empresa instalará cámaras orientadas al conductor para detectar distracción y emitir una alerta en cabina. El sistema recibe una imagen del conductor y debe decidir, en tiempo casi real, si la conducta es segura o distractora.

- **Quién recibe la alerta y cuándo:** el propio conductor, en el momento en que se detecta la distracción, con el vehículo en marcha.
- **Qué desencadena:** una señal sonora/visual discreta en cabina (y, opcionalmente, un registro para el gestor de flota).
- **Restricciones del vehículo:** cómputo limitado (hardware embebido), una sola cámara, latencia baja. Por eso se evalúa tanto una red pesada (ResNet18) como una CNN ligera propia.
- **Compromiso de negocio:** una alerta que no se dispara deja pasar un riesgo real; una que se dispara sin motivo hace que el conductor deje de prestarle atención. Este compromiso se cuantifica en la §8.

---

## 2. Datos y análisis descriptivo

### 2.1 Construcción del dataset (según la fuente)

Según el artículo de *Data in Brief*, el conjunto se recolectó en **octubre de 2024 en Savar/Ashulia (Dhaka, Bangladesh)**, con **178 conductores de 20 a 50 años** en vehículos particulares y buses, usando **dos teléfonos (iPhone 11 y Moto Edge 50 Fusion)**. El preprocesamiento reportado incluye filtrado de mediana, ecualización de histograma y reescalado a 224×224.

**Aumento de datos aplicado por los autores (crítico para la partición).** El artículo es inconsistente en este punto:
- La sección 3.3 describe un aumento **en línea durante el entrenamiento**: rotación aleatoria (hasta 15°), volteo horizontal, ajuste de brillo y recorte aleatorio.
- Las secciones 3.3–3.4 mencionan además una **expansión fuera de línea** (incluye *zoom*) y afirman que *"las imágenes extendidas se guardaron en la misma carpeta que su clase original"*.

La segunda afirmación implica que el dataset publicado **puede contener copias aumentadas de una misma foto mezcladas con las originales**. Esto es exactamente la condición que invalida una partición aleatoria (una copia en entrenamiento y otra casi idéntica en prueba inflan las métricas). Es la justificación central de nuestra partición por grupos (§3).

### 2.2 Auditoría propia (`auditoria_datos.py`)

| Métrica | Valor |
|---|---|
| Imágenes válidas | 7.276 |
| Clases | 5 |
| Duplicados exactos (MD5) | 0 |
| Pares casi-idénticos (dHash, Hamming ≤ 6) | 99.878 |

**Distribución por clase** (figura `m2_distribucion_clases.png`): dataset moderadamente balanceado.

| Clase | Imágenes | % |
|---|---|---|
| safe_driving | 1.679 | 23,1 % |
| texting_phone | 1.561 | 21,5 % |
| talking_phone | 1.513 | 20,8 % |
| turning | 1.339 | 18,4 % |
| other_activities | 1.184 | 16,3 % |

**Resolución e iluminación.** El 91 % de las imágenes son 640×480; hay ~430 fotos de alta resolución (hasta 3072×4096), coherentes con las dos cámaras de teléfono. La iluminación varía de forma apreciable entre clases (brillo medio en escala de grises), lo que introduce un factor de confusión si el modelo aprende la luz en vez de la conducta.

**Hipótesis de dificultad.** Esperamos que `talking_phone` y `other_activities` sean las más difíciles de separar: en ambas el conductor tiene una mano fuera del volante y la cabeza puede estar girada, mientras que `texting_phone` (mirada baja al teléfono) y `turning` (volante girado) tienen señales visuales más distintivas. La matriz de confusión (§6) confirma esta hipótesis.

---

## 3. Partición sin fuga de información

### 3.1 Método (`particion_sin_fuga.py`)

1. **Huella perceptual.** A cada imagen se le calcula un *difference hash* (dHash) de 64 bits, robusto a cambios de brillo, compresión y escala. Se compara también contra el espejo horizontal, porque el aumento incluye volteo.
2. **Agrupamiento por similitud.** Dos imágenes con distancia de Hamming ≤ 3 se consideran casi idénticas. Se construye un grafo con esas aristas y se toman sus **componentes conexas**: si A≈B y B≈C, entonces A, B y C caen en el mismo grupo. Resultado: **2.162 grupos** (el mayor con 321 imágenes, consistente con ráfagas de fotogramas de una misma sesión).
3. **Reparto por grupo, estratificado.** Los **grupos completos** (no las imágenes) se asignan a train/val/test con proporción 70/15/15, minimizando el error respecto al objetivo de cada clase para mantener el balance.

### 3.2 Verificación

El script comprueba explícitamente que **ningún grupo quede partido** entre particiones:

| Partición | Imágenes |
|---|---|
| train | 5.015 |
| val | 1.127 |
| test | 1.134 |

**Grupos partidos entre particiones: 0** (figura `m2_distribucion_particiones.png`). Esto garantiza que ninguna imagen casi idéntica a una de entrenamiento aparezca en validación o prueba *bajo el umbral ≤3*.

> **Limitación honesta:** la auditoría detecta pares hasta Hamming ≤ 6, pero el agrupamiento usa ≤ 3. Los pares con distancia 4–6 podrían seguir cruzando particiones. Una verificación más fuerte (similitud de *embeddings* de una red preentrenada) quedó pendiente por tiempo. Como se verá en §6 y §9, hay evidencia (brecha validación–prueba) de que algo de fuga residual o de dificultad diferencial persiste.

---

## 4. Fundamentación matemática

### 4.1 Convolución

Una capa convolucional aplica un conjunto de filtros aprendidos sobre la imagen. Para una entrada $X$ con $C_{in}$ canales y un filtro $W$ de tamaño $k\times k$, la salida en el canal $o$ y la posición $(i,j)$ es:

$$Z^{(o)}_{i,j} = b^{(o)} + \sum_{c=1}^{C_{in}} \sum_{u=1}^{k} \sum_{v=1}^{k} W^{(o)}_{c,u,v}\, X_{c,\, i+u,\, j+v}$$

Es decir, cada neurona de salida mira solo una ventana local (campo receptivo) y **comparte los pesos** $W^{(o)}$ en toda la imagen. Esto reduce parámetros frente a una capa densa y da **invarianza a traslación**: el mismo patrón (un borde, una mano) se detecta esté donde esté.

### 4.2 Pooling

El *max pooling* reduce la resolución tomando el máximo de cada ventana:

$$P_{i,j} = \max_{(u,v)\in \mathcal{V}_{i,j}} Z_{u,v}$$

Reduce el cómputo, amplía el campo receptivo de las capas siguientes y aporta robustez a pequeñas traslaciones. Nuestra CNN usa `MaxPool2d(2)` tras cada bloque y un `AdaptiveAvgPool2d(1)` final (promedio global) para resumir cada mapa en un número.

### 4.3 Normalización por lotes (*batch normalization*)

Para cada canal, dado un lote de activaciones $\{z_1,\dots,z_m\}$, se normaliza con la media y varianza del lote y luego se reescala con parámetros aprendidos $\gamma,\beta$:

$$\mu = \frac{1}{m}\sum_{i} z_i, \qquad \sigma^2 = \frac{1}{m}\sum_i (z_i-\mu)^2$$
$$\hat z_i = \frac{z_i-\mu}{\sqrt{\sigma^2+\epsilon}}, \qquad y_i = \gamma\,\hat z_i + \beta$$

Estabiliza y acelera el entrenamiento al mantener las activaciones en una escala controlada. En inferencia se usan media y varianza acumuladas en el entrenamiento, no las del lote.

### 4.4 Softmax y entropía cruzada desde la verosimilitud multinomial

La última capa produce un vector de *logits* $\mathbf{o}=(o_1,\dots,o_K)$ que *softmax* convierte en probabilidades:

$$\hat y_k = \mathrm{softmax}(\mathbf o)_k = \frac{e^{o_k}}{\sum_{j=1}^{K} e^{o_j}}$$

**Derivación de la pérdida.** Para una imagen, la etiqueta es una categoría $y\in\{1,\dots,K\}$. Modelamos la observación como una distribución **multinomial de un solo ensayo** (categórica) con probabilidades $\hat{\mathbf y}$. Si $\mathbf{t}$ es el vector *one-hot* de la etiqueta real, la verosimilitud de esa observación es:

$$p(\mathbf t \mid \hat{\mathbf y}) = \prod_{k=1}^{K} \hat y_k^{\,t_k}$$

Maximizar la verosimilitud equivale a minimizar su logaritmo negativo, que es la **entropía cruzada**:

$$\mathcal{L} = -\log p(\mathbf t\mid\hat{\mathbf y}) = -\sum_{k=1}^{K} t_k \log \hat y_k = -\log \hat y_{c}$$

donde $c$ es la clase correcta (los demás $t_k$ son 0). Promediada sobre el lote, es la función que optimizamos (`CrossEntropyLoss`). Su gradiente respecto a los logits tiene la forma simple $\partial \mathcal L/\partial o_k = \hat y_k - t_k$, lo que hace el entrenamiento numéricamente estable.

### 4.5 Ajuste fino (*transfer learning*)

Una red preentrenada en ImageNet ya tiene en su **cuerpo** filtros útiles (bordes, texturas, formas). El ajuste fino reemplaza la **cabeza** (la capa final) por una nueva de $K=5$ salidas y reentrena. Para no destruir los filtros preentrenados con los gradientes grandes de la cabeza recién inicializada, usamos dos técnicas:

- **Calentamiento:** las primeras $E_0$ épocas se congela el cuerpo ($\nabla_{\text{cuerpo}}=0$) y solo aprende la cabeza.
- **Tasas diferenciadas:** al descongelar, el cuerpo usa una tasa de aprendizaje menor, $\eta_{\text{cuerpo}} = \alpha\,\eta_{\text{cabeza}}$ con $\alpha=0{,}1$, de modo que se ajusta suavemente.

### 4.6 Transformaciones de aumento de datos

En entrenamiento aplicamos, en línea, transformaciones que preservan la etiqueta para que el modelo no memorice fotos concretas:

- **Rotación** aleatoria $\theta\sim U(-10°,10°)$.
- **Perturbación de color**: brillo, contraste y saturación con factor aleatorio (±20 %, ±15 %).

No usamos volteo horizontal en entrenamiento porque intercambiaría izquierda/derecha del conductor, que es información relevante para `turning`. Todas las entradas se normalizan con la media y desviación de ImageNet: $x' = (x/255 - \mu)/\sigma$.

### 4.7 Métricas de clasificación

Con $TP,FP,FN$ por clase:

$$\text{Precisión} = \frac{TP}{TP+FP}, \qquad \text{Sensibilidad (recall)} = \frac{TP}{TP+FN}, \qquad F1 = \frac{2\,PR}{P+R}$$

El **F1 macro** promedia el F1 de las cinco clases sin ponderar por tamaño, de modo que la clase minoritaria (`other_activities`) pesa igual que las demás. La **exactitud** es la fracción global de aciertos.

### 4.8 Interpretabilidad: Grad-CAM

Grad-CAM resalta las regiones de la imagen que más influyen en la clase predicha $c$. Sea $A^k$ el $k$-ésimo mapa de activación de la última capa convolucional. Se ponderan los mapas por la importancia media del gradiente de la salida $o_c$:

$$\alpha_k = \frac{1}{Z}\sum_{i,j} \frac{\partial o_c}{\partial A^k_{i,j}}, \qquad L_{\text{Grad-CAM}} = \mathrm{ReLU}\!\left(\sum_k \alpha_k A^k\right)$$

El `ReLU` conserva solo lo que **aporta a favor** de la clase. El mapa se superpone a la imagen: si el calor cae sobre el conductor y el teléfono, el modelo mira lo correcto; si cae sobre el fondo, está usando un atajo espurio.

---

## 5. Modelos y protocolo

### 5.1 Regla de comparación justa

- **Mismos datos y partición** para los tres modelos (los `.npz` de la caché y `m2_particiones.csv`).
- **Presupuesto de búsqueda explícito** (ver abajo).
- **30 semillas** para la configuración final de cada red, reportando media, desviación, mejor y peor.
- **Número de parámetros entrenables** reportado para cada modelo.

### 5.2 Los tres modelos

| Modelo | Descripción | Parámetros entrenables |
|---|---|---|
| **Referencia** | ResNet18 preentrenada **congelada** como extractor + regresión logística multinomial | 2.565 |
| **(a) CNN desde cero** | 4 bloques Conv+BatchNorm+ReLU+MaxPool y cabeza con *dropout*; entrenada sin pesos previos | 390.181 |
| **(b) ResNet18 ajuste fino** | ResNet18 preentrenada, cabeza nueva de 5 clases, calentamiento + tasas diferenciadas | 11.179.077 |

### 5.3 Búsqueda de hiperparámetros y presupuesto

Sobre ResNet18 se exploró una **rejilla** variando la tasa de aprendizaje
($\eta \in \{10^{-3},\, 3\cdot10^{-4}\}$) y el dropout ($\{0{,}3,\ 0{,}5\}$), con 2 épocas de
calentamiento: **4 configuraciones**, cada una entrenada 6 épocas con una semilla, y elegidas por
**F1 macro en validación** (script `buscar_hiperparametros.py`, paso `busqueda` de `main.py`). El
**presupuesto** —número de configuraciones y tiempo total— queda registrado en
`resultados/busqueda_resnet18.json`, como exige la regla de comparación justa. La búsqueda es
deliberadamente modesta por el límite de cómputo (GPU de Kaggle, ≈2 h); el `config.yaml` permite
ampliar la rejilla sin tocar el código.

La configuración ganadora se reentrenó con **30 semillas** (§6). Para la **CNN desde cero**, por
tiempo, se fijó una sola configuración, lo que se declara explícitamente (la regla exige **reportar**
el presupuesto, no igualarlo entre familias). La referencia logística se ajustó una vez ($C=1$).
Tiempo medio por semilla: ResNet18 ≈ 71 s, CNN ≈ 80 s.

Configuración final: imágenes 160×160, Adam/AdamW, aumento de datos. ResNet18: 12 épocas, 2 de
calentamiento, $\eta=10^{-3}$, $\alpha=0{,}1$. CNN: 40 épocas, parada temprana con paciencia 8.

---

## 6. Evaluación

### 6.1 Resultados globales (30 semillas, conjunto de prueba)

| Modelo | Exactitud | F1 macro | Mediana (F1) |
|---|---|---|---|
| Referencia (logística) | 0,585 | 0,559 | — |
| **(b) ResNet18 ajuste fino** | **0,896 ± 0,017** | **0,894 ± 0,017** | 0,895 |
| (a) CNN desde cero | 0,613 ± 0,209 | 0,582 ± 0,230 | 0,679 |

- ResNet18 supera a la referencia por **+31 puntos** de exactitud y es muy estable (mejor 0,921, peor 0,844). El boxplot (`m2_boxplots_semillas.png`) muestra una caja muy estrecha.
- La CNN desde cero apenas iguala a la referencia en promedio y es **extremadamente inestable** (ver §9, hallazgo 1).

### 6.2 Matriz de confusión y métricas por clase (mejor modelo, ResNet18, semilla 42)

Figura `m2_matriz_confusion.png`. Exactitud en prueba: 0,898.

| Clase | Precisión | Sensibilidad | F1 | Soporte |
|---|---|---|---|---|
| other_activities | 0,699 | 0,848 | 0,767 | 178 |
| safe_driving | 0,881 | 0,885 | 0,883 | 252 |
| talking_phone | 1,000 | 0,822 | 0,902 | 269 |
| texting_phone | 0,924 | 0,992 | 0,957 | 234 |
| turning | 0,990 | 0,950 | 0,970 | 201 |

**Lectura.** `texting_phone` y `turning` son casi perfectas (señales visuales claras). El punto débil es `other_activities`: su precisión es 0,70 porque recibe falsos positivos de otras clases. En particular, **40 de las 269 imágenes de `talking_phone` se predicen como `other_activities`** (la mano en la oreja se confunde con "otra actividad"), tal como anticipaba la hipótesis de §2.2.

### 6.3 Aciertos y errores (figuras `m2_aciertos.png`, `m2_errores.png`)

Se muestran los 10 aciertos y 10 errores más seguros. **Hallazgo relevante:** varios de los "errores" más seguros corresponden a imágenes donde la **etiqueta original es dudosa** —por ejemplo, la misma conductora con las manos en el volante etiquetada como `other_activities` y predicha `safe_driving` con 100 % de confianza—. Esto sugiere **ruido de etiquetado** en el dataset: parte del "error" medido no es error del modelo, sino de la anotación, y la exactitud real podría estar subestimada.

---

## 7. Interpretabilidad (Grad-CAM)

Figura `m2_gradcam.png`: fila superior, imagen original; fila inferior, mapa de calor Grad-CAM (rojo = más influyente en la clase predicha). Izquierda, 6 aciertos; derecha, 6 errores. Responde la pregunta del enunciado: **¿el modelo mira al conductor y al teléfono, o al fondo?**

**El modelo mira al conductor, no al fondo.** En todas las imágenes el calor se concentra en la zona central de la cabina —torso del conductor, manos y volante— y no en las ventanas, el fondo ni el asiento del acompañante. Es una buena señal: el modelo no se apoya en un atajo espurio del entorno, sino en la postura y la posición de las manos.

**Pero no se fija en el teléfono, que es la señal discriminante.** La atención se queda abajo (manos, volante, regazo) y rara vez sube hasta la cabeza y la mano a la altura de la oreja. Esto explica el error dominante `talking_phone`→`other_activities` (§6.2): en esas imágenes el conductor sostiene el teléfono junto a la oreja, pero el modelo mira la postura general del cuerpo en vez del gesto mano-oreja-teléfono; si la postura se parece a conducción normal, se equivoca con alta confianza.

**Localización gruesa.** La última capa convolucional opera a baja resolución (mapas pequeños sobre imágenes de 160 px), así que el mapa es difuso y marca regiones amplias, no el teléfono con precisión. Para producción convendría una entrada de mayor resolución o una arquitectura que preserve el detalle, de modo que la alerta se fundamente en el objeto (el teléfono) y no solo en la postura.

En conjunto, Grad-CAM confirma que el modelo aprendió a mirar al conductor (correcto) pero que su debilidad es no localizar el teléfono, coherente con la clase más confundida.

---

## 8. Preguntas de negocio

### 8.1 Política de alertas (figura `m2_politica_alertas.png`)

**Agrupación propuesta:**
- **Sin alerta:** `safe_driving`, `turning` (el conductor atiende la vía; girar es una maniobra normal).
- **Con alerta:** `other_activities`, `talking_phone`, `texting_phone` (distracción).

La probabilidad de alerta es $P(\text{alerta}) = \hat y_{\text{other}} + \hat y_{\text{talking}} + \hat y_{\text{texting}}$. **El umbral se elige solo con validación**, nunca con prueba.

**Criterio:** como no detectar una distracción es el error grave (riesgo de accidente) y una falsa alarma solo molesta, fijamos una meta alta de detección (≥95 % de distracciones en validación) y, entre los umbrales que la cumplen, tomamos el más alto (menos falsas alarmas). Resultado: **umbral = 0,82**.

| Conjunto | Falsas alarmas / 1000 | Distracciones no detectadas / 1000 |
|---|---|---|
| Validación | 11,0 | 49,0 |
| **Prueba** | **39,7** | **67,5** |

La curva completa de compromiso (falsas alarmas vs. distracciones perdidas) permite a la empresa elegir otro punto según el costo relativo que asigne a cada error.

### 8.2 Generalización a Colombia

El modelo se entrenó con datos de **Dhaka (Bangladesh)**: vehículos, tableros, vestimenta, tipo de volante (posible conducción por la izquierda) e iluminación tropical específicos. En una flota colombiana cabe esperar **caída de desempeño** por cambio de dominio. Antes de implementar:
1. Recolectar un conjunto de validación propio con los vehículos y conductores reales de la empresa.
2. Medir la caída y, si es grande, hacer **ajuste fino con datos locales** (aprovechando que ResNet18 ya trae buenas características).
3. Vigilar que el modelo no se apoye en atajos (Grad-CAM) que no se transfieran.

### 8.3 Medidas preventivas

Además de la alerta: campañas de concientización sobre el uso del teléfono, bloqueo del teléfono en marcha, descansos programados (la clase `other_activities` incluye somnolencia), y revisión manual de los casos de baja confianza del modelo antes de sancionar a un conductor, dado el ruido de etiquetado detectado.

---

## 9. Limitaciones y hallazgos

**Hallazgo 1 — La CNN desde cero es bimodal.** De 30 semillas, ~11 se cortan en las primeras épocas (exactitud media 0,37) y ~12 entrenan hasta la época 17–20 (exactitud 0,77–0,85). Causa probable: el criterio de parada elige la mejor época por **pérdida de validación**, que en esta red es muy inestable (picos hasta 6,3; ver `m2_curvas_cnn_scratch.png`); una época 1 "con suerte" gana y la parada corta antes de que la red aprenda. Mitigación posible: elegir la mejor época por F1 de validación y prohibir parar antes de la época 15.

**Hallazgo 2 — Validación supera a prueba ~5 puntos en los tres modelos.** Como el sesgo es sistemático, apunta a la **partición**: la agrupación con Hamming ≤ 3 no separa todos los casi-duplicados (la auditoría ve pares hasta ≤ 6), o el conjunto de prueba es genuinamente más difícil. Verificación con *embeddings* pendiente.

**Hallazgo 3 — Ruido de etiquetado.** Los errores más seguros del modelo son en buena parte etiquetas dudosas (§6.3), coherente con que los autores guardaron imágenes "extendidas" junto a las originales (§2.1).

---

## 10. Cacería de la alucinación

Registro de errores del asistente de IA detectados y corregidos durante el trabajo (requisito del curso).

**Hallazgo A — Umbral de alerta optimizado en la dirección equivocada.**
El primer criterio propuesto por la IA para elegir el umbral *minimizaba las falsas alarmas* sujeto a un recall de validación ≥ 0,90. En un sistema de seguridad vial eso es peligroso: prioriza no molestar sobre no dejar pasar distracciones. Se detectó al revisar que el umbral resultante (0,935) dejaba **119 distracciones no detectadas por cada 1000** en prueba. Corrección: invertir el criterio a "detectar ≥95 % de distracciones y, entre esos, minimizar falsas alarmas" (umbral 0,82; 67/1000 no detectadas). *Lección:* la métrica a optimizar debe derivarse del costo del error, no de la conveniencia matemática.

**Hallazgo B — Suposición de una API desactualizada.**
La IA escribió `ax.boxplot(..., labels=...)`, válido en versiones viejas de Matplotlib pero eliminado en la 3.9+ (`TypeError: unexpected keyword 'labels'`). Se corrigió fijando las etiquetas con `set_xticklabels`. *Lección:* el código generado por IA puede asumir versiones de librerías que no coinciden con el entorno; siempre ejecutar antes de confiar.

---

### Anexo: figuras del repositorio

`m2_distribucion_clases.png`, `m2_ejemplos_clases.png`, `m2_distribucion_particiones.png`, `m2_boxplots_semillas.png`, `m2_curvas_resnet18.png`, `m2_curvas_cnn_scratch.png`, `m2_matriz_confusion.png`, `m2_aciertos.png`, `m2_errores.png`, `m2_politica_alertas.png`, `m2_gradcam.png`.

**Fuentes:** [Dataset en Mendeley](https://data.mendeley.com/datasets/mzb4b6dff3/1) · [Artículo en Data in Brief (PMC)](https://pmc.ncbi.nlm.nih.gov/articles/PMC12019831)
