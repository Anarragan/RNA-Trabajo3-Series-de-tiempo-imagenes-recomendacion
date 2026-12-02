# Módulo 3: ¿Qué destino de viaje le recomendamos a cada cliente?

Como valor agregado para sus clientes, la empresa lanzará una línea de turismo internacional en alianza con operadores turísticos, comenzando con destinos en India. El sistema sugiere a cada cliente los destinos que probablemente le interesen, a partir de su historial, sus preferencias declaradas y las interacciones de otros usuarios. Una buena recomendación genera un viaje y fideliza al cliente; una mala hace que ignore las siguientes.

> **Resultado principal, en una línea:** con 30 particiones y semillas distintas, la red Two-Tower BPR obtiene un NDCG@10 medio de 0,0056 frente a 0,0054 del SVD y 0,0044 de Popularidad, pero la diferencia **no es estadísticamente significativa** (Wilcoxon pareado: p = 0,45 frente a SVD; p = 0,052 frente a Popularidad). El dataset es sintético y muy disperso, así que el módulo se presenta como prueba de concepto.

---

## Datos

- **Procedencia y versión de los datos:** Descargado de Kaggle (versión 1 del dataset *Travel Recommendation Dataset* de Aman Mehra, consulta verificada en noviembre de 2026). https://www.kaggle.com/datasets/amanmehra23/travel-recommendation-dataset. Los cuatro archivos CSV almacenados en `Modulo_3/datos/` corresponden a los archivos originales descargados sin modificaciones previas; toda limpieza y cruce se realiza de forma reproducible en `preparacion_datos.py` y `preprocesamiento.py`.
- **Usuarios:** 999. **Destinos:** 1.000.
- **Interacciones únicas (usuario, destino):** 1.998, de las dos tablas `UserHistory` (`ExperienceRating`) y `Reviews` (`Rating`), unidas y sin duplicados. Solo 858 de los 999 usuarios (85,9 %) tienen al menos una.
- **Interacciones positivas (Rating ≥ 3):** 1.167.
  - Entrenamiento: 729 (675 usuarios)
  - Validación: 114 (114 usuarios)
  - Prueba: 324 (324 usuarios)
- **Escala de calificaciones:** 1 a 5, casi uniforme (404, 427, 386, 399 y 382 interacciones por nota); media 2,964.
- **Densidad de la matriz usuario-destino:** 0,2 %.
- **Variables:**
   | Tabla | Variables |
   |---|---|
   | `users` (7) | `UserID`, `Name`, `Email`, `Preferences`, `Gender`, `NumberOfAdults`, `NumberOfChildren` |
   | `dest` (6) | `DestinationID`, `Name`, `State`, `Type`, `Popularity`, `BestTimeToVisit` |
   | `inter` (6, construida) | `UserID`, `DestinationID`, `Rating`, `Fuente`, `u_idx`, `i_idx` |
- **¿Datos reales o sintéticos?** Sintéticos, según la documentación de Kaggle, y se nota en los datos:
  - Los 1.000 destinos son **5 destinos repetidos 200 veces** (Taj Mahal, Goa Beaches, Jaipur City, Kerala Backwaters, Leh Ladakh). Cada nombre tiene un único `Type` y un único `State`, así que el tipo determina el destino salvo por `Popularity` y el id.
  - Los 999 usuarios tienen solo **3 combinaciones de preferencias**, 333 usuarios cada una: «Beaches, Historical», «Nature, Adventure» y «City, Historical».
  - Las calificaciones son casi uniformes y no dependen del tipo de destino.
  - Por todo esto las métricas de ranking alcanzables están acotadas, y los resultados no son evidencia de desempeño en producción.
- **Nombre de categoría:** el dataset trae `Beach` en destinos y `Beaches` en preferencias; el preprocesamiento los unifica como `Beaches` (`preprocesamiento.py`).

---

## Tareas

### 1. Caso de uso

- **Quién:** el cliente de la empresa, en la app móvil y en el correo de bienvenida; la decisión comercial (qué destino promocionar) es del equipo de marketing.
- **Qué se muestra:** los K = 10 destinos más probables, y hasta 20 en «ver más».
- **Con qué información:** el historial del cliente (si existe), sus preferencias declaradas en el registro, su género y el número de adultos y niños del grupo.
- **Clientes nuevos (arranque en frío):** sin historial, el sistema usa solo preferencias y datos del perfil. Se comparan tres estrategias (ver Evaluación).

### 2. Análisis descriptivo

Datos en `resultados/analisis_descriptivo_*.csv`.

- **Usuarios con pocas interacciones:** 39,34 % tiene 1 o menos; 67,37 %, 2 o menos; 86,89 %, 3 o menos.
- **Concentración en destinos:** el top-10 de destinos reúne el 3,20 % de las interacciones y el top-50 el 13,46 %. Si fueran uniformes, el top-10 tendría 1 %. Cada destino tiene en promedio 2 interacciones y ninguno pasa de 7.
- **Gini de popularidad observada:** 0,3832, moderado.

**Hipótesis sobre qué explica las preferencias**, probadas con los datos del módulo:

| Id | Hipótesis | Resultado |
|---|---|---|
| H1 | El género influye en el tipo de destino | **Rechazada.** Las proporciones por tipo son casi iguales en mujeres y hombres (de 18,8 % a 21,3 % en todos los tipos). |
| H2 | Las preferencias declaradas predicen el tipo de destino visitado | **No se sostiene.** El 42,3 % de las interacciones coincide con una preferencia declarada, frente a 40 % que se esperaría al azar (2 de 5 tipos); entre las positivas, 41,9 %. |
| H3 | Los usuarios con niños eligen más Nature y Beaches que City e Historical | **Rechazada.** Con niños, la proporción de Beach es menor (18,3 % frente a 20,5 %) y la de Nature, igual (20,6 %). El 33,8 % de los usuarios no tiene niños. |
| H4 | Los destinos con más `Popularity` reciben más interacciones | **Rechazada.** Correlación de Spearman de −0,011 (p = 0,72). Que el top-10 reúna 3,2 % en vez de 1 % es variación esperable con tan pocas interacciones por destino. |
| H5 | El tipo de destino condiciona la calificación | **Rechazada.** Calificación media por tipo entre 2,90 (Nature) y 3,04 (Historical). |

**Qué significa esto:** el dataset casi no tiene señal. Las preferencias declaradas no anticipan lo que el usuario visitó, y esto explica por qué ningún modelo logra métricas altas.

### 3. Partición

**Leave-One-Out por usuario, con semilla fija `SEED = 42`**, sobre las interacciones positivas (Rating ≥ 3):

- Usuario con 3 o más positivas: 1 a prueba, 1 a validación y el resto a entrenamiento.
- Con 2 positivas: 1 a prueba y 1 a entrenamiento.
- Con 1 positiva: va a entrenamiento.

Un `assert` en `preparacion_datos.py` verifica que ningún par (usuario, destino) esté en dos particiones. Las interacciones con Rating < 3 no se usan para evaluar el ranking. Todos los modelos usan este mismo preprocesamiento y esta misma partición.

### 4. Modelos de referencia

| Modelo | Descripción | Archivo |
|---|---|---|
| **Popularidad** | Los K destinos con más interacciones positivas en entrenamiento, sin los que el usuario ya vio. | `recomendacion_popularidad.py` |
| **SVD** | `TruncatedSVD` de 32 componentes sobre la matriz usuario-destino de calificaciones. Explica el 16,43 % de la varianza. | `svd.py` |

### 5. Red neuronal

**Two-Tower con pérdida BPR** (`red_neuronal.py`, hiperparámetros centralizados en `config.py`):

- **Torre de usuario:** embedding (999 × 32) concatenado con 10 atributos → Linear(42→64) → ReLU → Dropout(0,25) → Linear(64→32) → normalización L2.
- **Torre de destino:** embedding (1.000 × 32) concatenado con 16 atributos → Linear(48→64) → ReLU → Dropout(0,25) → Linear(64→32) → normalización L2.
- **Puntaje:** producto punto de los dos vectores × 5.
- **Pérdida BPR:** −log σ(puntaje positivo − puntaje negativo), con 5 negativos por positivo muestreados con probabilidad proporcional a (frecuencia + 1)^0,75.
- **Arranque en frío:** durante el entrenamiento, el embedding de identidad del usuario se pone en cero en el 30 % de los casos. Así la red aprende a recomendar solo con los atributos, que es lo que usa la app para perfiles nuevos.
- **Optimizador:** AdamW (weight decay 5·10⁻⁴), recorte de gradiente a 5, parada temprana con paciencia de 7 épocas sobre el NDCG@10 de validación.
- **Parámetros entrenables: 74.016.**

**Atributos de usuario (10):** 5 binarias de preferencias (Adventure, Beaches, City, Historical, Nature), género en one-hot, adultos y niños estandarizados, y una binaria «tiene niños». **Atributos de destino (16):** 5 binarias de tipo (mismo orden que las preferencias), `State` y `BestTimeToVisit` en one-hot, y `Popularity` estandarizada.

**Búsqueda de hiperparámetros: 6 configuraciones**, una sola semilla, criterio NDCG@10 de validación (`resultados/busqueda_hiperparametros.csv`, figura `fig3`):

| Config | emb | oculta | lr | dropout | Parámetros | Época | NDCG@10 val |
|---|---|---|---|---|---|---|---|
| C1 | 16 | 32 | 0,003 | 0,20 | 34.960 | 4 | 0,00577 |
| C2 | 16 | 32 | 0,001 | 0,25 | 34.960 | 1 | 0,00000 |
| **C3** | 32 | 64 | 0,003 | 0,25 | 74.016 | 13 | **0,01486** |
| C4 | 32 | 64 | 0,001 | 0,25 | 74.016 | 10 | 0,00877 |
| C5 | 32 | 64 | 0,001 | 0,35 | 74.016 | 9 | 0,01110 |
| C6 | 64 | 128 | 0,001 | 0,30 | 164.416 | 5 | 0,00846 |

> **Nota de consistencia.** La búsqueda favoreció C3 (lr = 0,003), pero las 30 corridas finales y el modelo guardado usan los valores por defecto de `config.py`, que corresponden a C4 (lr = 0,001, misma arquitectura y mismos 74.016 parámetros). La validación tiene solo 114 usuarios y el NDCG@10 de una sola semilla varía mucho, así que la diferencia entre C3 y C4 no es concluyente. Es una limitación que se declara aquí.

### 6. Evaluación

**Métricas:** Precision@K, Recall@K, NDCG@K y cobertura del catálogo, con K = 10. Se excluyen los destinos que el usuario ya vio en entrenamiento (y en validación, en `red_neuronal.py`) y se evalúa contra su destino de prueba.

**Una sola semilla (42), `main.py`** (`resultados/evaluacion_todos_k10.csv`). Es una sola partición y una sola inicialización, así que sirve de referencia y no de conclusión:

| Modelo | Precision@10 | Recall@10 | NDCG@10 | Cobertura | Parámetros | Tiempo (s) |
|---|---|---|---|---|---|---|
| Popularidad | 0,0003 | 0,0031 | 0,0012 | 1,5 % | 0 | 0,013 |
| SVD (32) | 0,0006 | 0,0062 | 0,0040 | 10,4 % | 63.968 | 0,038 |
| Two-Tower BPR | 0,0015 | 0,0154 | 0,0069 | 11,1 % | 74.016 | 3,1 |

**30 semillas, tres modelos sobre la misma partición de cada semilla** (`comparar.py`, `resultados/ndcg10_30_semillas.csv`, figura `figuras/fig_boxplot_ndcg10.png`). En cada semilla se cambia la partición y la inicialización, y los tres modelos usan los mismos datos:

| Modelo | NDCG@10 media | Desv. estándar | Mejor | Peor |
|---|---|---|---|---|
| Popularidad | 0,0044 | 0,0024 | 0,0092 | 0,0009 |
| SVD | 0,0054 | 0,0029 | 0,0156 | 0,0013 |
| Two-Tower BPR | 0,0056 | 0,0030 | 0,0124 | 0,0000 |

- La red supera al SVD en 17 de las 30 semillas y a Popularidad en 20 de 30.
- **Pruebas de Wilcoxon pareadas por semilla:** red frente a SVD, p = 0,45; red frente a Popularidad, p = 0,052; SVD frente a Popularidad, p = 0,21. Ninguna diferencia es significativa al 5 %.
- La variación entre particiones pesa más que la diferencia entre modelos: Popularidad pasa de 0,0009 a 0,0092 según la partición. Por eso la comparación con una sola semilla (arriba) exagera la ventaja de la red.

**Las otras métricas de la red en 30 corridas** (`red_neuronal.py`, partición fija de la semilla 42 y 30 inicializaciones; `resultados/resumen_twotower.csv`):

| Métrica | Media | Desv. estándar | Mínimo | Máximo |
|---|---|---|---|---|
| Precision@10 | 0,00124 | 0,00060 | 0,00031 | 0,00278 |
| Recall@10 | 0,01245 | 0,00604 | 0,00309 | 0,02778 |
| NDCG@10 | 0,00579 | 0,00299 | 0,00093 | 0,01139 |
| Cobertura | 14,2 % | 3,4 % | 6,3 % | 20,6 % |

Los modelos de referencia solo tienen las 30 semillas en NDCG@10.

**Arranque en frío (usuarios nuevos simulados, 324 usuarios de prueba, K = 10):**

| Estrategia | Precision@10 | Recall@10 | NDCG@10 | Cobertura |
|---|---|---|---|---|
| 1. Top-K de Popularidad | 0,0012 | 0,0123 | 0,0054 | 0,3 % |
| 2. Híbrido: preferencias (0,70) + popularidad (0,30) | 0,0015 | 0,0154 | 0,0055 | 2,7 % |
| 3. Two-Tower sin embedding de identidad | 0,0012 | 0,0123 | 0,0050 | 7,3 % |

(Filas 1 y 2 en `simulacion_cold_start_k10.csv`; fila 3 en `comparacion_cold_start.csv`.) El híbrido pasa de unos 4 a unos 5 aciertos sobre 3.240 recomendaciones: una diferencia de un solo acierto, que no permite elegir estrategia por exactitud. Donde sí hay diferencia clara es en la **cobertura del catálogo**: 0,3 % con Popularidad, 2,7 % con el híbrido y 7,3 % con la red.

**Por nivel de actividad** (`resumen_actividad_usuarios.csv`): los usuarios de baja actividad (1 interacción en entrenamiento) tienen Precision@10 de 0,0014; los de alta actividad (2,3 en promedio) tienen 0, porque el modelo no acierta ninguno de sus destinos de prueba.

**Recomendaciones para 5 usuarios con perfiles distintos:** `resultados/recomendaciones_5_usuarios.csv`, con preferencias, historial y Top-10.

---

## Regla de comparación justa

| Condición | Cómo se cumple |
|---|---|
| **Mismos datos** | Los tres modelos usan `preparacion_datos.py` y `preprocesamiento.py`; en `comparar.py` se usa la misma partición de cada semilla para los tres. |
| **Presupuesto de búsqueda** | Popularidad: sin hiperparámetros. SVD: **1** configuración (32 componentes, sin búsqueda). Red: **6** configuraciones definidas en `config.py`. La red recibió más ajuste que las referencias y aun así no las supera de forma significativa. |
| **Tiempo de cómputo** | Búsqueda de la red: 10,3 s (suma de `busqueda_hiperparametros.csv`). 30 entrenamientos finales de la red: 35,9 s (`resultados_corridas_twotower.csv`; media de 1,2 s por corrida, con parada temprana en la época 4,5 en promedio). Un ajuste del SVD: 0,04 s; Popularidad: 0,01 s. `comparar.py` registra el tiempo total en consola. |
| **30 semillas** | Semillas 42 a 71, para los tres modelos en `comparar.py` y para la red en `red_neuronal.py`. Se reporta media, desviación, mejor y peor. |
| **Complejidad** | Popularidad: 0. SVD: 63.968 valores (999 + 1.000) × 32; no se entrena por gradiente. Two-Tower: 74.016 parámetros entrenables. |

---

## Respuestas a las preguntas de negocio

### 1. Usuarios nuevos (arranque en frío)

Tres estrategias comparadas (tabla en la sección 6). **Recomendación:** usar el híbrido de preferencias y popularidad, o la red con embedding de identidad en cero, y no Popularidad pura. No por exactitud (la diferencia es de un acierto en 324 usuarios), sino porque **diversifican el catálogo**: la cobertura pasa de 0,3 % a 2,7 % (híbrido) o 7,3 % (red). Con este dataset las preferencias declaradas casi no predicen lo visitado (H2), así que la mejora en exactitud no debe esperarse en producción hasta validarla con datos reales.

### 2. Concentración de la demanda

Medición sobre las recomendaciones de la red a todos los usuarios (`resumen_analisis_negocio.csv`):

| Métrica | Valor | Datos observados |
|---|---|---|
| Gini de las recomendaciones | 0,9583 | 0,3832 |
| Destinos recomendados al menos una vez | 118 de 1.000 (11,8 %) | — |
| Participación del top-10 | 43,53 % | 3,20 % |
| Participación del top-50 | 88,75 % | 13,46 % |

**Implicación:** si la empresa siguiera las recomendaciones tal cual, la demanda se concentraría en pocos destinos (Taj Mahal y Leh Ladakh) y el resto quedaría sin uso, unas 2,5 veces más concentrado que lo observado. En producción conviene añadir diversificación (MMR, temperatura o penalización de popularidad).

### 3. Campaña

Simulación en `simulacion_campana_negocio.csv`: usuarios agrupados en 5 clústeres, se elige el destino más recomendado de cada uno y se impacta al 20 % de los elegibles, con CTR de 5 % y CVR de 10 % (**supuestos**, no medidos).

| Clúster | Destino | Usuarios elegibles | Impactados | Clics esperados | Conversiones esperadas |
|---|---|---|---|---|---|
| 0 | Taj Mahal | 164 | 33 | 1,65 | 0,165 |
| 1 | Taj Mahal | 214 | 43 | 2,15 | 0,215 |
| 2 | Leh Ladakh | 222 | 45 | 2,25 | 0,225 |
| 3 | Leh Ladakh | 221 | 45 | 2,25 | 0,225 |
| 4 | Leh Ladakh | 172 | 35 | 1,75 | 0,175 |
| **Total** | — | **993** | **201** | **10,05** | **1,005** |

**Recomendación:** promocionar **Leh Ladakh** a los clústeres 2, 3 y 4 (615 elegibles, 0,625 conversiones esperadas), o **Taj Mahal** a los clústeres 0 y 1 (378 elegibles, 0,38 conversiones). La cifra de conversiones depende por completo de los supuestos de CTR y CVR.

---

## Aplicación web

`app_recomendacion.py`, con modelos ya entrenados (no reentrena nada). Se abre con un solo comando desde `Modulo_3/`:

```bash
streamlit run app_recomendacion.py

- **Resultados:** un desplegable muestra los resultados de prueba y los parámetros entrenables.
- El archivo también expone `main()` para incluirse como página de la app integrada de los tres módulos.

---

## Ejecución

Desde `Modulo_3/`, con el entorno activado (usando el `requirements.txt` de la raíz del repositorio). Los datos están en `datos/` y los modelos ya entrenados en `modelos/`.

| Comando | Qué hace | ¿Reentrena? |
|---|---|---|
| `streamlit run app_recomendacion.py` | Aplicación web interactiva | No |
| `python main.py --pasos todo [--reentrenar]` | Ejecuta todo el módulo en orden: descriptivo, modelos, búsqueda/30 corridas, semillas, negocio y figuras | Solo si falta un modelo o con `--reentrenar` |
| `python main.py --modelo {popularidad,svd,red_neuronal,todos} [--reentrenar]` | Evalúa (o reentrena) los modelos con una semilla y exporta `resultados/evaluacion_<modelo>_k<K>.csv` | Solo si falta un modelo o con `--reentrenar` |
| `python red_neuronal.py [--reentrenar]` | Búsqueda de 6 configuraciones, 30 corridas de la red, métricas y modelo guardado | Solo si falta el `.pt` o con `--reentrenar` |
| `python comparar.py [--demo]` | 30 semillas de los tres modelos (5 con `--demo`) y `figuras/fig_boxplot_ndcg10.png` | Sí (en memoria) |
| `python analisis_descriptivo.py` | Análisis descriptivo (`resultados/analisis_descriptivo_*.csv`) | No |
| `python negocio.py` | Preguntas de negocio (`resultados/*_negocio.csv`) | No |
| `python arquitectura_diagrama.py` | Diagrama de arquitectura (`figuras/fig0_*`) | No |
| `python figuras_modulo3.py` | Figuras `fig1` a `fig6` en `figuras/` | No |

## Figuras (`figuras/`)

| Figura | Contenido |
|---|---|
| `fig0` | Arquitectura Two-Tower (capas, dimensiones y parámetros) |
| `fig1` | Cola larga de interacciones por usuario y por destino |
| `fig2` | Curvas de aprendizaje con la época de parada temprana |
| `fig3` | Búsqueda de hiperparámetros (NDCG@10 de validación por configuración) |
| `fig4` | Métricas según K |
| `fig5` | Curva de Lorenz y Gini de las recomendaciones |
| `fig6` | Embeddings de destinos (t-SNE) |
| `fig_boxplot_ndcg10` | NDCG@10 de los tres modelos en 30 semillas (`figuras/fig_boxplot_ndcg10.png`) |

---

## Limitaciones

- **Datos sintéticos con poca señal:** 5 destinos repetidos, 3 combinaciones de preferencias y calificaciones casi uniformes. Las preferencias no predicen lo visitado (H2) y ninguna hipótesis de preferencias se confirma.
- **Pocos datos de evaluación:** 324 usuarios de prueba y un solo acierto posible por usuario. Una diferencia de un acierto cambia la métrica en 0,0003.
- **Ninguna diferencia entre modelos es significativa** al 5 % (ver 30 semillas).
- **Configuración final de la red:** la búsqueda eligió C3, pero los resultados finales usan C4 (ver nota de consistencia).
- **Perfiles nuevos en la app:** durante el entrenamiento solo se vieron 3 combinaciones de preferencias. Elegir otras (por ejemplo, solo «Playas») es válido, pero la red nunca vio ese tipo de perfil.
- **Campaña:** CTR y CVR son supuestos.

---

## Fuentes

**Dataset**
- Mehra, A. (2024). Travel Recommendation Dataset [India Travel Recommender System Dataset]. Kaggle. https://www.kaggle.com/datasets/amanmehra23/travel-recommendation-dataset

**Arquitectura Two-Tower y BPR**
- Rendle, S., Freudenthaler, C., Gantner, Z., & Schmidt-Thieme, L. (2009). BPR: Bayesian Personalized Ranking from Implicit Feedback. UAI, 452–461. https://www.auai.org/uai2009/papers/UAI2009_0139_48141db02b9f0b02bc7158819ebfa2c7.pdf
- Covington, P., Adams, J., & Sargin, E. (2016). Deep Neural Networks for YouTube Recommendations. RecSys, 191–198. https://www.researchgate.net/publication/307573656_Deep_Neural_Networks_for_YouTube_Recommendations
- Yang, J., Yi, X., Cheng, D. Z., Hong, L., Li, Y., Wang, S. X., Xu, T., & Chi, E. H. (2020). Mixed Negative Sampling for Learning Two-tower Neural Networks in Recommendations. WWW '20 Companion, 441–447. https://doi.org/10.1145/3366424.3386195

**Filtrado colaborativo clásico**
- Koren, Y., Bell, R., & Volinsky, C. (2009). Matrix Factorization Techniques for Recommender Systems. Computer, 42(8), 30–37. https://doi.org/10.1109/MC.2009.263
- Sarwar, B., Karypis, G., Konstan, J., & Riedl, J. (2000). Application of Dimensionality Reduction in Recommender System: A Case Study. ACM WebKDD 2000 Workshop.

**Arranque en frío**
- Schein, A. I., Popescul, A., Ungar, L. H., & Pennock, D. M. (2002). Methods and Metrics for Cold-Start Recommendations. SIGIR, 253–260. https://dl.acm.org/doi/10.1145/564376.564421

**Surveys y fundamentos**
- Zhang, S., Yao, L., Sun, A., & Tay, Y. (2019). Deep Learning Based Recommender System: A Survey and New Perspectives. ACM Computing Surveys, 52(1), 1–38. https://doi.org/10.1145/3285029

**Métricas**
- Järvelin, K., & Kekäläinen, J. (2002). Cumulated Gain-based Evaluation of IR Techniques. ACM TOIS, 20(4), 422–446. https://doi.org/10.1145/582415.582418
- Manning, C. D., Raghavan, P., & Schütze, H. (2008). Introduction to Information Retrieval. Cambridge University Press. https://nlp.stanford.edu/IR-book/

**Optimizador e interpretabilidad**
- Loshchilov, I., & Hutter, F. (2019). Decoupled Weight Decay Regularization. ICLR. https://arxiv.org/abs/1711.05101
- van der Maaten, L., & Hinton, G. (2008). Visualizing Data using t-SNE. JMLR, 9, 2579–2605. https://www.jmlr.org/papers/v9/vandermaaten08a.html
