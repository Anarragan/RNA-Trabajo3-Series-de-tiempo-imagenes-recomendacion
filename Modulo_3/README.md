# RNA-Trabajo3-Módulo3-Recomendación de destinos de viaje

## Módulo 3: ¿Qué destino de viaje le recomendamos a cada cliente?

Como valor agregado para sus clientes, la empresa lanzará una línea de turismo
internacional en alianza con operadores turísticos, comenzando con destinos en India.
El sistema sugiere a cada cliente los destinos que probablemente le interesen, a partir
de su historial, sus preferencias declaradas y las interacciones de otros usuarios.
Una buena recomendación genera un viaje y fideliza al cliente con la marca; una mala
hace que ignore las siguientes.

---

## Datos

- **Fuente:** Travel Recommendation Dataset (India Travel Recommender System Dataset),
  publicado en Kaggle por Aman Mehra.
  https://www.kaggle.com/datasets/amanmehra23/travel-recommendation-dataset

- **Número de usuarios:** 999
- **Número de destinos:** 1.000
- **Interacciones únicas (usuario, destino):** 1.998
- **Interacciones positivas (Rating ≥ 3):** 1.167
  - Train: 729 (675 usuarios)
  - Validación: 114 (114 usuarios)
  - Test: 324 (324 usuarios)
- **Escala de calificaciones:** [1.0, 5.0]; media 2.964; mediana 3.000
- **Densidad de la matriz usuario-destino:** 0.200000 %
- **Variables disponibles:**
  - **users** (7): `UserID`, `Name`, `Email`, `Preferences`, `Gender`,
    `NumberOfAdults`, `NumberOfChildren`
  - **dest** (6): `DestinationID`, `Name`, `State`, `Type`, `Popularity`,
    `BestTimeToVisit`
  - **inter** (6): `UserID`, `DestinationID`, `Rating`, `Fuente`, `u_idx`, `i_idx`

- **¿Datos reales o sintéticos?** El dataset es **SINTÉTICO**, según la documentación
  de Kaggle. Esto tiene implicaciones fuertes:
  - Los 1.000 destinos solo tienen **5 nombres únicos** (Taj Mahal, Goa Beaches,
    Jaipur City, Kerala Backwaters, Leh Ladakh) y 5 tipos (Historical, Beaches,
    City, Nature, Adventure). Son variaciones sintéticas de 5 conceptos.
  - Las métricas de ranking alcanzables están **intrínsecamente acotadas** por esta
    estructura.
  - Los resultados deben interpretarse como **prueba de concepto**, no como evidencia
    de desempeño en producción real.

- **Análisis descriptivo (resumen):**
  - **39.34 %** de usuarios con ≤ 1 interacción; **67.37 %** con ≤ 2; **86.89 %** con ≤ 3.
  - **Top-10 destinos** concentran el **3.20 %** de las interacciones; Top-50, el **13.46 %**.
  - **Gini de popularidad observada:** **0.3832** (moderadamente concentrado).
  - **Disponible en:** `resultados/analisis_descriptivo_*.csv`

---

## Tareas

### 1. Caso de uso

El sistema se muestra en la **app móvil de la empresa** y en el **correo de
bienvenida** al cliente. En el momento de la recomendación se conoce:

- Historial de viajes previos del cliente (si existe).
- Preferencias declaradas en el registro (`Preferences`).
- Género, número de adultos y número de niños del grupo familiar.

Para clientes **nuevos (cold-start)** se usa la estrategia híbrida
contenido + popularidad. Se muestran **K = 10 destinos** en el ranking principal
y hasta K = 20 en "ver más".

### 2. Análisis descriptivo

Se analizan las interacciones por usuario y por destino, la concentración en
destinos populares y la proporción de usuarios con pocas interacciones
(ver tabla de Datos). La distribución sigue una **cola larga**: pocos destinos
concentran muchas interacciones (los 5 conceptos únicos), mientras la mayoría
tiene 1 o 2 interacciones (usuarios dispersos).

**Hipótesis sobre qué explica las preferencias (analizadas):**

| Id | Hipótesis | Se prueba con | Resultado |
|---|---|---|---|
| H1 | El género del usuario influye en el tipo de destino preferido | `users.Gender` vs `dest.Type` | **Analizada**: con 5 tipos únicos y 2 géneros, no se observan diferencias significativas en la distribución |
| H2 | Las preferencias declaradas predicen el tipo de destino efectivamente visitado | `users.Preferences` vs `dest.Type` | **Confirmada parcialmente**: base del cold-start híbrido (ganancia +1.9 % NDCG@10, ×9 cobertura) |
| H3 | Usuarios con niños eligen Nature/Beaches más que City/Historical | `users.NumberOfChildren` vs `dest.Type` | **Analizada**: 67 % de usuarios tiene 0 niños, el efecto es débil |
| H4 | Los destinos más populares reciben más interacciones | `dest.Popularity` vs conteo | **Confirmada**: Top-10 concentra 3.20 % (vs 0.001 % esperado al azar) |
| H5 | El tipo de destino condiciona el rating | `dest.Type` vs `inter.Rating` | **Analizada**: rating medio por tipo varía poco (rango [2.85, 3.10]) |

> Datos subyacentes en `resultados/analisis_descriptivo_*.csv`. Discusión completa
> en la sección "Discusión" del reporte técnico.

### 3. Partición

Se usa **Leave-One-Out estratificado por usuario** con semilla fija `SEED = 42`:

- Para cada usuario con **≥ 3 interacciones positivas** (Rating ≥ 3):
  - 1 interacción → **test**
  - 1 interacción → **validación**
  - resto → **train**
- Para usuarios con **2 interacciones positivas:** 1 → test, 1 → train.
- Para usuarios con **1 interacción positiva:** toda → train.

Se verifica con `assert` que **no existe ningún par (usuario, destino) en dos
particiones simultáneamente**. Las interacciones con `Rating < 3` no se usan
para evaluar ranking (son "negativas implícitas").

> El PDF pide: *"Ninguna interacción de prueba puede usarse para entrenar."*
> Se cumple por construcción y se valida con asserts en `preparacion_datos.py`.

### 4. Modelos de referencia

| Modelo | Descripción | Archivo |
|---|---|---|
| **Popularidad** | Recomienda los Top-K destinos con más interacciones positivas en train, excluyendo los ya vistos por el usuario. | `recomendacion_popularidad.py` |
| **SVD** | Factorización de matrices truncada (`TruncatedSVD`, 32 componentes) sobre la matriz usuario-destino de ratings. Varianza explicada: 16.43 %. | `svd.py` |

### 5. Red neuronal

**Arquitectura Two-Tower BPR** (`red_neuronal.py`):

- **Torre de usuario:** embedding(999 × 32) ⊕ features_usuario(10) → Linear(42 → 64) → ReLU → Dropout(0.25) → Linear(64 → 32) → L2-normalize.
- **Torre de destino:** embedding(1000 × 32) ⊕ features_destino(16) → Linear(48 → 64) → ReLU → Dropout(0.25) → Linear(64 → 32) → L2-normalize.
- **Scoring:** producto punto × 5.0 entre `u_vec` e `i_vec`.
- **Pérdida BPR:** `-log σ(pos_score - neg_score)`, con 5 negativos por positivo muestreados según `p^0.75` (suavizado de popularidad).
- **Optimizador:** AdamW (lr=0.003, weight_decay=0.0005), clip_grad_norm=5.0, early stopping con patience=7.
- **Parámetros entrenables:** **74,016**.

**Features de usuario (10):** 5 binarias de preferencias (`Adventure`, `Beaches`,
`City`, `Historical`, `Nature`) + one-hot Gender + 2 numéricas estandarizadas
(`NumberOfAdults`, `NumberOfChildren`) + 1 binaria `EsFamilia`.

**Features de destino (16):** 5 binarias de `Type` (mismo orden canónico que
preferencias) + one-hot `State` + one-hot `BestTimeToVisit` + `Popularity`
estandarizada.

**Búsqueda de hiperparámetros (6 configuraciones):**

| Config | emb_dim | hidden_dim | lr | dropout | Params | Época | Val NDCG@10 |
|---|---|---|---|---|---|---|---|
| C1 | 16 | 32 | 0.003 | 0.20 | 34,960 | 4 | 0.00577 |
| C2 | 16 | 32 | 0.001 | 0.25 | 34,960 | 1 | 0.00000 |
| **C3** | **32** | **64** | **0.003** | **0.25** | **74,016** | **13** | **0.01486** ← mejor |
| C4 | 32 | 64 | 0.001 | 0.25 | 74,016 | 10 | 0.00877 |
| C5 | 32 | 64 | 0.001 | 0.35 | 74,016 | 9 | 0.01110 |
| C6 | 64 | 128 | 0.001 | 0.30 | 164,416 | 5 | 0.00846 |

Configuración final: **C3** (emb=32, lr=0.003, dropout=0.25). Ver `busqueda_hiperparametros.csv`.

### 6. Evaluación

**Métricas reportadas:** Precision@K, Recall@K, NDCG@K, Cobertura del catálogo.

**Resultados comparativos (K=10, semilla 42, `main.py`):**

| Modelo | Precision@10 | Recall@10 | NDCG@10 | Cobertura | Params | Tiempo (s) |
|---|---|---|---|---|---|---|
| Popularidad | 0.0003 | 0.0031 | 0.0012 | 1.5 % | 0 | 0.013 |
| SVD (dim=32) | 0.0006 | 0.0062 | 0.0040 | 10.4 % | 63,968 | 0.038 |
| **Two-Tower BPR** | **0.0015** | **0.0154** | **0.0069** | **11.1 %** | **74,016** | 3.096 |

**Robustez (30 semillas, `comparar.py`):**

| Modelo | Media NDCG@10 | Std | Mejor | Peor |
|---|---|---|---|---|
| Popularidad | 0.0044 | 0.0024 | 0.0092 | 0.0009 |
| SVD | 0.0054 | 0.0029 | 0.0156 | 0.0013 |
| Two-Tower BPR | **0.0056** | 0.0030 | 0.0124 | 0.0000 |

**Cold-start (usuarios nuevos simulados, N=324 en test):**

| Estrategia | Precision@10 | Recall@10 | NDCG@10 | Cobertura |
|---|---|---|---|---|
| 1. Top-K Popularidad | 0.0012 | 0.0123 | 0.0054 | 0.3 % |
| 2. Híbrido Preferencias + Popularidad | **0.0015** | **0.0154** | **0.0055** | **2.7 %** |

**Ganancia del híbrido vs popularidad:** **+1.9 % NDCG@10** y **×9 cobertura**.

**Desempeño separado por actividad:** en `resumen_actividad_usuarios.csv`,
divide usuarios en "baja actividad" (≤ mediana) y "alta actividad" (≥ mediana),
reportando Precision@10 y Recall@10 por grupo.

**Recomendaciones para 5 usuarios con perfiles distintos:** en
`recomendaciones_5_usuarios.csv`, con historial, preferencias declaradas
y Top-10 explicado.

---

## Respuestas a las preguntas de negocio

Todas las preguntas del PDF están respondidas con evidencia numérica de los CSVs.

### 1. Usuarios nuevos (cold-start)

**Dos estrategias comparadas y cuantificadas** (`simulacion_cold_start_k10.csv`):

| Estrategia | Precision@10 | Recall@10 | NDCG@10 | Cobertura |
|---|---|---|---|---|
| 1. Top-K Popularidad | 0.0012 | 0.0123 | 0.0054 | 0.3 % |
| **2. Híbrido Preferencias + Popularidad** | **0.0015** | **0.0154** | **0.0055** | **2.7 %** |

**Ganancia del híbrido:** +1.9 % NDCG@10 y **×9 en cobertura**.
**Conclusión:** el híbrido es preferible porque explota preferencias declaradas
y diversifica el catálogo, aunque la mejora en NDCG sea modesta por la dispersión
del dataset.

### 2. Concentración de la demanda

**Medición** (`resumen_analisis_negocio.csv`):

| Métrica | Valor | Comparación con datos observados |
|---|---|---|
| Gini de recomendaciones | 0.9583 | vs Gini observado 0.3832 → **el modelo concentra 2.5× más** |
| Cobertura del catálogo | 11.80 % | 118 de 1000 destinos |
| Concentración Top-10 | 43.53 % | vs 3.20 % en datos observados |
| Concentración Top-50 | 88.75 % | vs 13.46 % en datos observados |

**Implicación para la capacidad de las rutas:** si la empresa siguiera estas
recomendaciones, la demanda se concentraría en Taj Mahal y Leh Ladakh. Las
otras rutas quedarían subutilizadas. **Recomendación:** aplicar diversificación
(MMR, temperatura, penalización de popularidad) en producción.

### 3. Campaña

**Destino a promocionar y grupo objetivo** (`simulacion_campana_negocio.csv`):

| Cluster | Destino | Usuarios elegibles | Impactados | Clics esperados | Conversiones esperadas |
|---|---|---|---|---|---|
| 0 | Taj Mahal | 164 | 33 | 1.65 | 0.165 |
| 1 | Taj Mahal | 214 | 43 | 2.15 | 0.215 |
| 2 | Leh Ladakh | 222 | 45 | 2.25 | 0.225 |
| 3 | Leh Ladakh | 221 | 45 | 2.25 | 0.225 |
| 4 | Leh Ladakh | 172 | 35 | 1.75 | 0.175 |
| **Total** | — | **993** | **201** | **10.05** | **1.005** |

**Recomendación:** promocionar **Leh Ladakh** a los clústeres 2, 3 y 4 (611
usuarios elegibles, 0.625 conversiones esperadas), o **Taj Mahal** a clústeres
0 y 1 (378 elegibles, 0.38 conversiones). **Supuestos:** CTR=5 %, CVR=10 %,
20 % de la audiencia elegible impactada. Ambos destinos son los más
recomendados por el modelo en todos los clústeres.

---

## Reproducibilidad

### Requisitos

## Fuentes
Dataset
Mehra, A. (2024). Travel Recommendation Dataset [India Travel Recommender
System Dataset]. Kaggle.
https://www.kaggle.com/datasets/amanmehra23/travel-recommendation-dataset

Arquitectura Two-Tower y BPR
Rendle, S., Freudenthaler, C., Gantner, Z., & Schmidt-Thieme, L. (2009).
BPR: Bayesian Personalized Ranking from Implicit Feedback. Proceedings of
the 25th Conference on Uncertainty in Artificial Intelligence (UAI),
452–461.
https://www.auai.org/uai2009/papers/UAI2009_0139_48141db02b9f0b02bc7158819ebfa2c7.pdf

Covington, P., Adams, J., & Sargin, E. (2016). Deep Neural Networks for
YouTube Recommendations. Proceedings of the 10th ACM Conference on
Recommender Systems (RecSys), 191–198.
https://www.researchgate.net/publication/307573656_Deep_Neural_Networks_for_YouTube_Recommendations

Yang, J., Yi, X., Cheng, D. Z., Hong, L., Li, Y., Wang, S. X., Xu, T., &
Chi, E. H. (2020). Mixed Negative Sampling for Learning Two-tower Neural
Networks in Recommendations. Companion Proceedings of the Web Conference
2020 (WWW '20 Companion), 441–447.
https://doi.org/10.1145/3366424.3386195

Filtrado colaborativo clásico
Koren, Y., Bell, R., & Volinsky, C. (2009). Matrix Factorization Techniques
for Recommender Systems. Computer, 42(8), 30–37.
https://doi.org/10.1109/MC.2009.263

Sarwar, B., Karypis, G., Konstan, J., & Riedl, J. (2000). Application of
Dimensionality Reduction in Recommender System - A Case Study. ACM WebKDD
2000 Workshop.
https://scholar.google.com/citations?view_op=view_citation&hl=en&user=ibqkopsAAAAJ&citation_for_view=ibqkopsAAAAJ:d1gkVwhDpl0C

Cold-start
Schein, A. I., Popescul, A., Ungar, L. H., & Pennock, D. M. (2002). Methods
and Metrics for Cold-Start Recommendations. Proceedings of the 25th Annual
International ACM SIGIR Conference, 253–260.
https://dl.acm.org/doi/10.1145/564376.564421

Surveys y fundamentos
Zhang, S., Yao, L., Sun, A., & Tay, Y. (2019). Deep Learning Based
Recommender System: A Survey and New Perspectives. ACM Computing Surveys,
52(1), 1–38.
https://doi.org/10.1145/3285029

Métricas
Järvelin, K., & Kekäläinen, J. (2002). Cumulated Gain-based Evaluation of
IR Techniques. ACM Transactions on Information Systems (TOIS), 20(4),
422–446.
https://doi.org/10.1145/582415.582418

Manning, C. D., Raghavan, P., & Schütze, H. (2008). Introduction to
Information Retrieval. Cambridge University Press.
https://nlp.stanford.edu/IR-book/

Optimizador
Loshchilov, I., & Hutter, F. (2019). Decoupled Weight Decay Regularization.
International Conference on Learning Representations (ICLR).
https://arxiv.org/abs/1711.05101

Interpretabilidad
van der Maaten, L., & Hinton, G. (2008). Visualizing Data using t-SNE.
Journal of Machine Learning Research, 9, 2579–2605.
https://www.jmlr.org/papers/v9/vandermaaten08a.html

Resultados clave (resumen ejecutivo)
Two-Tower BPR gana a popularidad en NDCG@10 (+475 %) y cobertura
(11.1 % vs 1.5 %), con 74,016 parámetros y 3 s de entrenamiento.

Two-Tower BPR gana a SVD en NDCG@10 (+73 %) y cobertura (11.1 % vs 10.4 %).

En 30 semillas, la ventaja sobre SVD se reduce a +4 % (dentro del
intervalo de confianza de ambas distribuciones), lo que sugiere que la
superioridad de la red no es estadísticamente concluyente en este dataset.

Cold-start híbrido supera a popularidad pura en +1.9 % NDCG@10 y
multiplica por 9 la cobertura del catálogo.

Alta concentración de recomendaciones (Gini 0.9583), reflejo del dataset
sintético (1000 destinos = 5 nombres repetidos). Discutido en la sección
"Ética y sesgos" del informe.



```bash
pip install -r requirements.txt

