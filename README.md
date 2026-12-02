# RNA-Trabajo3-Series-de-tiempo-imagenes-recomendacion

## Modulo 1: ¿Cuantas personas viajan en 30 dias?

Eso hace que la empresa sepa cuantos vehivulos despachar y con cuantos conductores.

- Numero de registros: 34.285.476 en los datos originales 2021–2023 (27.392.028 de tipo ORIGEN); 236.520 en la base final (216 rutas × 1.095 días)
- Numero de variables: 10 descargadas del conjunto; 22 en la base final (`data/base_demanda.csv`) pues se incluyen las variables exogenas
- Periodo cubierto: 2021 - 2023
- Rutas analizadas: 216 rutas origen–destino (108 pares en ambos sentidos), de 1.861 en los datos originales

- Significado de las variables, citado del diccionario oficial del conjunto (Superintendencia de Transporte, datos.gov.co, conjunto `eh75-8ah6`, pestaña "Columnas"), y lo que se encontró en los datos:

   | Variable | Significado según el diccionario | Lo que traen los datos | Inconsistencia |
   |---|---|---|---|
   | `TERMINAL` | Sede de la terminal desde donde se realizan y reportan los despachos | Nombre de la terminal (texto) | — |
   | `CLASE_VEHICULO` | "Identificador numérico dado por el RUNT" | Texto: BUS, BUSETA, MICROBUS, CAMIONETA, CAMPERO, AUTOMOVIL | **Sí**: no es numérico |
   | `NIVEL_SERVICIO` | "1 BASICO - CORRIENTE, 2 LUJO, 3 CORRIENTE DIRECTO" | Texto (BASICO, …), no el código | **Sí**: texto en lugar de código |
   | `MUNICIPIO_ORIGEN_RUTA` | Código DIVIPOLA del municipio de origen | Código de 5 dígitos | — |
   | `MUNICIPIO_DESTINO_RUTA` | "Código DIVIPOLA del **departamento** de destino" | Código de **municipio** de 5 dígitos | **Sí**: el diccionario dice departamento |
   | `FECHA_DESPACHO` | Fecha del despacho, "DD/MM/YYYY" | "2023 Jan 01 12:00:00 AM" | **Sí**: otro formato (se convierte) |
   | `HORA_DESPACHO` | Hora en formato 24 h (hh) | Entero 0–23 | — |
   | `TIPO_DESPACHO` | "1 = origen, 2 = tránsito" | Texto ORIGEN / TRANSITO | **Sí**: texto en lugar de código |
   | `DESPACHOS` | Número de vehículos que salen desde la terminal | Entero | — |
   | `PASAJEROS` | Pasajeros que abordaron desde la terminal; en tránsito solo los que abordaron en esa terminal | Entero; 3.557.597 filas de origen con 0 pasajeros | Despachos con 0 pasajeros: se tratan como faltantes (tarea 2) |

   Otras inconsistencias:
   - **Cobertura de 2024.** Los registros de 2024 son muy pocos. Si se incluyeran, el modelo aprendería una caída de demanda que no existe, así que se retiraron de la base.
   - **Pasajeros por despacho.** En el entrenamiento hay rutas con 0,05 pasajeros por despacho (`resultados/negocio/parametros_ruta.csv`), y la ocupación observada en promedio es de 36–41 % de las sillas (`p1_validacion_capacidad.csv`). Esto sugiere que `DESPACHOS` cuenta también salidas con muy pocos pasajeros reportados en origen.

   > Aclaración (`src/conocimiento/cobertura_mensual.py` → `data/cobertura_mensual.csv`): en 2023 reportan entre 49 y 51 terminales por mes. En 2024, enero no tiene registros; de febrero a octubre reportan entre 1 y 3 terminales, en noviembre 5 y en diciembre 40. Diciembre de 2024 suma 153.444 pasajeros, 1,8 % de los de diciembre de 2023.

## Tareas:
   
1. Caso de uso:
   - **Quién:** el jefe de planeación de operaciones de la empresa, junto con talento humano para la programación de conductores.
   - **Para qué decisión:** cuántos despachos programar por ruta y día, cuántos vehículos tener disponibles (propios, arrendados o por convenio) y cuántos conductores programar.
   - **Con cuánta anticipación:** el día t, cada 30 días, se pronostican los días t+1 a t+30. Los 30 días de anticipación permiten firmar arriendos y convenios y publicar los turnos.
   - **Con qué información:** solo los pasajeros observados hasta t y el calendario (festivos, puentes, recesos escolares, Semana Santa, fin de año), que se publica con años de anticipación. Ninguna entrada depende de información posterior a t; `restricciones_covid` se excluye de los modelos porque se decretaba con pocos días de aviso (lista de entradas en `src/comun.py`).

2. Construccion de las series de tiempo:
   - Variable objetivo: y(r, d) = pasajeros que abordan en ORIGEN, en la ruta r, el día d. Cada sentido es una ruta distinta !!!!! TRANSITO se analiza aparte !!!!.
   - Selección de rutas: se conservan las rutas con registro en al menos el 90 % de los días, en ambos sentidos, medido solo en el entrenamiento (2021–2022). La validación y la prueba no intervienen en la selección, pues ese dato no se conoce el día de la decisión; si una ruta se deteriora después, esos días quedan como faltantes.
   - Registros: Agrupamos y filtramos los registros para que siguieran la estructura de un solo regitro por ruta y dia .

   - Tratamiento de datos faltantes y anomalos:
   Se construyó un calendario diario (2021–2023) por ruta. Los días sin registros, los días con cero pasajeros y los registros inválidos se trataron como datos faltantes, no como demanda cero, dado que la ausencia de viajes registrados no implica necesariamente ausencia de demanda. Para las entradas del modelo, estos valores se imputaron con la mediana de hasta cuatro días anteriores del mismo día de la semana. No se utilizaron como objetivos de entrenamiento ni evaluación.

   Los valores atípicos se identificaron mediante el puntaje z robusto (mediana y MAD, umbral de 3,5), comparando cada observación con hasta ocho días anteriores del mismo día de la semana. Se marcaron para revisión, conservando sus valores originales.
   Resumen de los datos
   Indicador	Cantidad
   Filas de origen (todas las rutas)	27.392.028
   Filas inválidas	0
   Filas con cero pasajeros	3.557.597
   Rutas en los datos originales	1.861
   Rutas en la base final	216
   Registros en la base final	236.520
   Días faltantes	8.273
   Valores atípicos detectados	21.717

3. Análisis descriptivo: hipótesis

   Se evalúan por ruta con datos de enero de 2021 a junio de 2023 (entrenamiento y validación); julio a diciembre de 2023 se reserva para la prueba.

   Una hipótesis por cada determinante de la demanda. Cada una se prueba con una columna de `data/base_demanda.csv`, y esa misma columna entra luego a los modelos como variable exógena.

   | Id | Determinante | Hipótesis: la demanda... | Columnas | Se compara con |
   |---|---|---|---|---|
   | H1 | Día de la semana | es mayor viernes y domingo que martes y miércoles | `dia_semana` | los demás días de semanas normales |
   | H2 | Festivos y puentes | sube el día de salida y el día de retorno de un puente, y el festivo aislado se parece a un domingo | `festivo`, `puente`, `puente_salida`, `puente_retorno` | los mismos días de semanas normales cercanas |
   | H3 | Temporadas escolares | sube en los recesos escolares de mitad de año, Semana Santa y octubre | `receso_escolar` (no incluye días de `temporada_fin_anio`) | días normales del mismo año |
   | H4 | Semana Santa | sube miércoles y jueves santo (salida) y domingo de Pascua (retorno) | `miercoles_santo`, `jueves_santo`, `domingo_pascua` | los mismos días de semanas normales cercanas |
   | H5 | Fin de año | sube entre el 15 de diciembre y el 15 de enero, y cae el 25 de diciembre y el 1 de enero | `temporada_fin_anio`, `navidad`, `anio_nuevo` | días normales de noviembre y de febrero cercanos |
   | H6 | Recuperación pospandemia | estuvo deprimida con las restricciones de 2021, crece en 2022 y se estabiliza en 2023 | `restricciones_covid`, `fecha` (tendencia) | los mismos meses del año anterior |

   **Criterio:** H1 a H5 se confirman si la mediana sube (o cae, en `navidad` y `anio_nuevo`) al menos 10 % frente a días del mismo tipo y se repite en cada año disponible. H6 se confirma si la demanda con `restricciones_covid = 1` es al menos 10 % menor, el crecimiento interanual es de al menos 10 % en 2022 y menor de 10 % en valor absoluto en el primer semestre de 2023. Si solo se cumple en parte, el resultado es parcial. Al final del análisis se reporta, por hipótesis y por ruta, cuántas rutas la confirman.

   **Tendencia y estacionalidad (por ruta):** mediana móvil de 28 días, perfiles por día de la semana y por mes, y descomposición semanal y anual (STL).

   **Limitaciones:** pandemia, fallas de reporte (`faltante`, `atipico`) y demanda limitada por la oferta (se observan pasajeros despachados, no la demanda total).

   **Resultados** (`src/conocimiento/hipotesis.py` → `resultados/descriptivo/hipotesis_resumen.csv`). Efecto = pasajeros del día / mediana del mismo día de la semana en semanas normales cercanas (±1 a 4 semanas). Veredicto general: confirmada si al menos la mitad de las 216 rutas la confirma en todos los años.

   | Hipótesis | Rutas que confirman / parcial / rechazan | Efecto mediano | Veredicto |
   |---|---|---|---|
   | H1 viernes y domingo > martes y miércoles | 26 / 71 / 119 | ×1,03 | **Rechazada**: el día de la semana pesa poco frente al calendario |
   | H2 salida de puente | 122 / 76 / 18 | ×1,24 | Confirmada |
   | H2 retorno de puente | 119 / 56 / 41 | ×1,28 | Confirmada |
   | H2 festivo aislado ≈ domingo | — | 0,76 de un domingo | Rechazada: el festivo aislado mueve menos gente que un domingo |
   | H3 receso escolar | 112 / 79 / 25 | ×1,21 | Confirmada |
   | H4 miércoles santo | 159 / 51 / 6 | ×1,93 | Confirmada |
   | H4 jueves santo | 60 / 66 / 90 | ×1,01 | Parcial: la salida se concentra el miércoles |
   | H4 domingo de Pascua | 171 / 42 / 3 | ×2,03 | Confirmada |
   | H5 temporada 15 dic – 15 ene | 148 / 61 / 7 | ×1,35 | Confirmada |
   | H5 cae el 25 de diciembre | 131 / 52 / 33 | ×0,67 | Confirmada |
   | H5 cae el 1 de enero | 139 / 38 / 39 | ×0,52 | Confirmada |
   | H6 pospandemia | 92 / 121 / 3 | restricciones: ×0,59 frente a 2022; 2022/2021: ×1,38; S1 2023/S1 2022: ×1,07 | Parcial: los tres hechos se cumplen en la mediana, pero no en todas las rutas |

   **Qué se confirmó:** la demanda la determina el calendario (puentes, Semana Santa, recesos y fin de año) mucho más que el día de la semana, y hubo una recuperación pospandemia fuerte en 2022 que se estabilizó en 2023. Esto justifica que los modelos reciban el calendario futuro como entrada y que el cuantil alto se recalibre por tipo de día (tarea 7).

4. Variables exógenas:

   `src/conocimiento/preparar_base.py` agrega a `data/base_demanda.csv` las columnas de calendario que calcula `src/conocimiento/variables_exogenas.py`. Se usan festivos, temporadas y eventos, y son exactamente las columnas de las hipótesis H1–H6. La información externa queda guardada en `data/externos/` con su fuente primaria (ver Fuentes). Todas se conocen más de 30 días antes de la decisión, salvo `restricciones_covid`: las restricciones se decretaban con pocos días de aviso, así que esa columna se usa solo en el análisis descriptivo de H6 y no es entrada de ningún modelo (ni de referencia ni red neuronal). La lista de entradas permitidas está en `src/comun.py`.

   | Información externa | Hipótesis | Columnas | Archivo |
   |---|---|---|---|
   | Calendario de festivos | H2 | `festivo`, `nombre_festivo`, `puente`, `puente_salida` (día hábil antes), `puente_retorno` (último día del puente) | `festivos_colombia.csv` |
   | Temporadas | H3, H4, H5 | `receso_escolar` (vale 0 dentro de `temporada_fin_anio` para no repetir el efecto), `miercoles_santo`, `jueves_santo`, `domingo_pascua`, `temporada_fin_anio` (15 dic – 15 ene), `navidad` (25 dic), `anio_nuevo` (1 ene) | `temporadas_escolares.csv` |
   | Eventos (solo análisis descriptivo) | H6 | `restricciones_covid` | `eventos.csv` |

   El día de la semana (`dia_semana`, H1) ya viene en la base, y la tendencia y la estacionalidad se obtienen de `fecha`. `pasajeros_modelo` no tiene vacíos; los modelos lo usan para construir los rezagos y `pasajeros` (solo días con `faltante = 0`) como objetivo.

5. Modelos de referencia (`src/modelos_referencia/`):
   - **Ingenuo estacional de 7 días:** ŷ(t+h) = y(t+h−7k), con k = ⌈h/7⌉ (el último valor conocido del mismo día de la semana).
   - **SARIMA(p,0,q)(P,1,1)₇**, un modelo por ruta: órdenes elegidos por MAE de validación en la grilla de `config/modelos.yaml` (16 combinaciones por ruta), reajustados con entrenamiento + validación. No tiene variables exógenas: no conoce el calendario, y por eso es un rival débil en puentes y fin de año.
   - Resultados en `resultados/modelos_referencia/` y en la tabla de la tarea 8.

6. Redes neuronales: MLP con ventanas de rezagos y GRU (`src/redes/`).

- Modelo global: una red para todas las rutas, con la ruta como embedding. Una red por ruta tendría unos 730 días de entrenamiento y multiplicaría por 216 la búsqueda y las 30 semillas; el modelo global además aprende de todas las rutas los efectos comunes (puentes, fin de año).
- Entradas iguales para las dos: ventana de L días de `pasajeros_modelo` escalado + calendario de esos días, calendario de los 30 días a pronosticar y la ruta. Salida directa de los 30 días. El MLP aplana la ventana; la GRU la recorre día a día.
- Escalado lineal por ruta (media y desviación solo con el entrenamiento) que se deshace antes de evaluar. Al ser lineal, el ingenuo y el SARIMA darían el mismo pronóstico con o sin él, así que no altera la comparación.
- Ventanas por ruta, sin mezclar rutas; todas las longitudes L se evalúan sobre las mismas fechas objetivo. Los días con `faltante = 1` no entran en la pérdida; los atípicos sí (muchos son puentes reales).
- Búsqueda: optimización bayesiana (Optuna, TPE) con el mismo presupuesto para las dos redes: mismo número de intentos, mismo muestreador, mismas épocas máximas y paciencia, mismos rangos en los hiperparámetros comunes y mismo criterio (MAE en validación, como el SARIMA). Solo cambian capas y unidades, propias de cada arquitectura.
- Final: la mejor configuración se reentrena con 30 semillas (entrenamiento + validación) y se evalúa una sola vez en prueba. Se reporta media, desviación, mejor y peor valor. El q90 se obtiene con los errores en validación, como en el ingenuo.
- Curva de aprendizaje y arquitectura: `curvas.py` repite una vez el entrenamiento de la mejor configuración (misma semilla de la búsqueda) y guarda la pérdida por época con la época de parada y las capas con sus dimensiones y parámetros. No cambia los resultados. `python curvas.py gru --solo-arquitectura` genera solo la tabla de capas, sin entrenar.
- **Selección del mejor modelo por validación**, nunca por prueba: MLP 79,4 frente a GRU 81,6 en MAE de validación (SARIMA 94,3; ingenuo 127,2). Lo hace `preguntas.py` (`mae_validacion()`).
- Mejores configuraciones (`<familia>_mejor.json`; figuras f10 y f11):

   | Red | Ventana | Capas × unidades | Dropout | Optimizador, lr | Embedding | Parámetros | Época conservada |
   |---|---|---|---|---|---|---|---|
   | MLP | 14 | 2 × 256 | 0,14 | AdamW, 2,9·10⁻⁴ | 16 | 287 646 | 31 de 40 |
   | GRU | 14 | 2 × 128 | 0,17 | Adam, 1,5·10⁻⁴ | 16 | 251 294 | 35 de 40 |

   La GRU paró cerca del máximo de épocas con una tasa de aprendizaje baja, así que probablemente aún tenía margen de mejora. Subir `redes.epocas_max` es lo primero que habría que probar si hubiera tiempo de GPU.
- Presupuesto, tiempo y parámetros entrenables de todos los modelos: `resultados/presupuesto.csv`.

Se ejecutan con `main.py` (ver Ejecución). Cada script también corre solo: `python busqueda.py gru`, `python semillas.py gru` (con `--rapido` se hace una prueba corta) y `python curvas.py gru`.

Salidas en `resultados/redes/`: `<familia>_busqueda.csv` (todas las configuraciones probadas), `<familia>_mejor.json`, `<familia>_semillas.csv` y `<familia>_resumen.csv` (30 semillas), `<familia>_predicciones.csv.gz`, `<familia>_margenes.csv.gz`, `<familia>_curva.csv` y `<familia>_arquitectura.csv`. La búsqueda y las 30 semillas se corrieron en Kaggle (2 × Tesla T4; `kaggle/`).

7. Función de pérdida:
   - Pronóstico puntual con pérdida L1 (error absoluto) enmascarada: solo cuentan los días con `faltante = 0`. Minimizar la L1 equivale a la máxima verosimilitud bajo un error de Laplace, y su solución es la mediana condicional de los pasajeros.
   - Por qué no Poisson, aunque la variable es un conteo: Poisson supone varianza igual a la media, y en el entrenamiento la varianza es en mediana 36 veces la media (por ruta y día de la semana; entre 9 y 163 veces en el 80 % central). Con conteos de cientos de pasajeros (352 en promedio) la naturaleza discreta pesa poco y lo que domina es la sobredispersión y los picos de puentes; la L1 es robusta a esos picos y no supone una varianza.
   - Cuantil alto P90 = pronóstico + cuantil 0,9 de los errores en validación, por ruta y semana del horizonte (igual en el ingenuo y en las redes; en el SARIMA sale de su desviación de pronóstico). Se evalúa con la pérdida cuantílica (pinball), que es la generalización de la L1 a cualquier cuantil: con τ = 0,5 es la mitad de la L1.
   - Por qué no binomial negativa: corrige la sobredispersión, pero penaliza los picos cuadráticamente (Var = λ + αλ²) y con conteos de cientos su ventaja discreta pesa poco. Derivaciones completas en [docs/fundamentacion_matematica.md](Modulo_1/docs/fundamentacion_matematica.md).
   - **Subcobertura del P90 y recalibración por tipo de día** (`src/recalibracion.py`, sin reentrenar). Con el margen original, la cobertura en prueba era 0,86–0,88: correcta en días normales (0,90–0,93), pero de 0,76–0,83 en festivos y puentes y de 0,61–0,79 en fin de año, porque el margen se calibró en ene–jun 2023, con pocos días de temporada. Se recalibra así:
     1. Se clasifica cada día por calendario (normal, festivo/puente, fin de año, 25 dic / 1 ene).
     2. Con los errores históricos del ingenuo estacional (2021 a jun-2023, conocidos antes de la prueba), normalizados por ruta, se mide cuánto más ancha es la cola superior de cada tipo de día frente a un día normal: ρ = (Q₀.₉ − Q₀.₅)_tipo / (Q₀.₉ − Q₀.₅)_normal. Resultado: festivo/puente ×1,54, fin de año ×2,24, normal ×1.
     3. El margen de cada modelo se multiplica por ρ del día. Se eligió el ajuste multiplicativo y no el aditivo antes de mirar la prueba, porque el aditivo trasladaría a las redes el sesgo del ingenuo, que no conoce el calendario. El aditivo se reporta como sensibilidad.

     | Modelo | Cobertura q90 original → recalibrada | Pinball original → recalibrada |
     |---|---|---|
     | Ingenuo | 0,864 → 0,913 | 31,3 → 27,7 |
     | SARIMA | 0,861 → 0,912 | 28,5 → 25,3 |
     | MLP | 0,877 → 0,909 | 23,8 → 23,7 |
     | GRU | 0,865 → 0,900 | 26,0 → 25,1 |

     La cobertura queda en el nominal y la pinball baja en los cuatro modelos, así que la mejora no se logra solo ensanchando la banda. Detalle por tipo de día en `resultados/evaluacion/cobertura_por_tipo.csv` y figura f13. Lo ideal sería entrenar la red con pérdida pinball para que aprenda el cuantil condicionado al calendario, pero eso requiere reentrenar y queda como trabajo futuro. La recalibración se activa o desactiva con `analisis.recalibrar_temporada` en `config/operacion.yaml`.

8. Evaluación (`src/evaluacion/evaluar.py`, métricas en `src/comun.py`):
   - Particiones temporales y origen rodante cada 30 días con horizonte de 30 días (ver Partición).
   - MAE, RMSE, MASE, WAPE, cobertura del q90 y pérdida cuantílica, por ruta y agregados, y por bloque del horizonte (días 1–7, 8–14, 15–30) y por día h. MASE divide el error de cada ruta por el MAE del ingenuo de 7 días dentro del entrenamiento, así es comparable entre rutas de distinto tamaño.
   - Se calcula desde las predicciones guardadas, sin reentrenar. Las redes se resumen sobre las 30 semillas (media, desviación, mejor y peor). Resultados en `resultados/evaluacion/`.

   **Resultados en prueba (jul–dic 2023, 216 rutas, 6 orígenes rodantes; redes: media ± desviación de 30 semillas):**

   | Modelo | MAE | RMSE | MASE | WAPE | Cobertura q90 (recal.) | Pinball q90 (recal.) |
   |---|---|---|---|---|---|---|
   | Ingenuo estacional | 108,4 | 236,9 | 1,219 | 24,3 % | 0,913 | 27,7 |
   | SARIMA | 100,9 | 227,8 | 1,079 | 22,6 % | 0,912 | 25,3 |
   | **MLP** | **80,0 ± 1,7** | **177,8 ± 5,7** | **0,914 ± 0,012** | **18,0 %** | 0,909 | **23,7** |
   | GRU | 83,1 ± 0,7 | 188,9 ± 1,5 | 0,937 ± 0,007 | 18,6 % | 0,900 | 25,1 |

   Por bloque del horizonte (MAE de la MLP): días 1–7: 84,9; 8–14: 77,4; 15–30: 78,9. El error no crece con el horizonte porque la salida es directa y el calendario futuro es conocido. La primera semana es la más difícil porque concentra días de transición. La MLP mejora 26 % al ingenuo y 21 % al SARIMA en MAE. La GRU es más estable entre semillas (desviación 0,7 frente a 1,7), pero queda detrás en todas las métricas (figura f12).

- Qué permite construir la base:

   | Paso del trabajo | Insumo en la base |
   |---|---|
   | Ingenuo estacional | `pasajeros_modelo` con rezago de 7 días (mismo día de la semana anterior) |
   | Modelo estadístico | SARIMA(p, d, q)(P, D, Q)₇ sobre `pasajeros_modelo`, sin variables exógenas: el valor de cada día es una combinación lineal de valores y errores pasados de la misma ruta, con ciclo semanal (s = 7) |
   | MLP y LSTM/GRU/Conv1D | ventanas de rezagos de `pasajeros_modelo` + calendario del día a pronosticar (conocido 30 días antes). Al tener 216 rutas con la misma estructura se puede entrenar un modelo por ruta o uno global con la ruta (`origen`, `destino`) como entrada |
   | Partición (`src/comun.py`) | entrenamiento ene 2021 – dic 2022, validación ene – jun 2023 (elegir configuraciones), prueba jul – dic 2023 (incluye puentes de agosto, octubre y noviembre y el fin de año 2023) |
- Insumos para las preguntas de negocio:

   | Pregunta | Qué se usa | De dónde sale |
   |---|---|---|
   | 1. Flota | pronóstico por ruta y día; despachos = ⌈pasajeros / (capacidad × ocupación objetivo)⌉; vehículos = ⌈despachos por sentido / vueltas por vehículo y día⌉ | pronóstico; `despachos` histórico (pasajeros por despacho observados); capacidad por `CLASE_VEHICULO`, horas de operación por `HORA_DESPACHO` (datos mensuales) y tiempo de ciclo por distancia DIVIPOLA; parámetros en `config/operacion.yaml`. Sensibilidad ±10 % sobre el pronóstico |
   | 2. Conductores | horas de conducción de la flota / horas por conductor, ajustado por descanso y ausentismo | `config/operacion.yaml`: CST arts. 161 y 172, Ley 2101 de 2021 (47 h semanales en la prueba), Resolución 315 de 2013 |
   | 3. Valor del pronóstico | pronóstico puntual vs. cuantil alto (p. ej. 90 %) de la mejor red y del mejor modelo de referencia; pasajeros sin atender y vehículos-día sobrantes contra `pasajeros` reales de la prueba | predicciones del periodo de prueba; costos en `config/operacion.yaml` |
   | 4. Temporada alta | vehículos y conductores en un puente o fin de año de la prueba frente a una semana normal; flota propia, arrendada o convenio | columnas `puente`, `temporada_fin_anio` para elegir las semanas; costos de arriendo y convenio en `config/operacion.yaml` |

* para el calculo de flota y vueltas es donde tenemos en cuenta el doble sentido de las rutas *

## Preguntas de negocio: respuestas

El informe completo se genera solo, con fórmulas, tablas, conclusiones y limitaciones: [resultados/negocio/respuestas.md](Modulo_1/resultados/negocio/respuestas.md) (`src/negocio/preguntas.py`). Usa la mejor red y la mejor referencia según la validación (MLP y SARIMA) y el P90 recalibrado por tipo de día. En resumen:

1. **Flota (ene 2024).** Con el pronóstico puntual se necesitan 3.120 vehículos; con el P90, 4.960, porque la primera quincena de enero es temporada. La flota responde casi en proporción a la demanda: ±10 % de demanda da unos ±9,9 % de flota. El parámetro más influyente es la capacidad por vehículo, empatado con la ocupación objetivo porque solo entran como producto. **Validación con la operación real:** la ocupación observada fue 36–41 % de las sillas, frente al 85 % objetivo. La flota calculada es la de una operación consolidada; con la ocupación actual se necesitarían unos 11.700 vehículos.
2. **Conductores.** 12.387 conductores con el P90 (2,5 por vehículo): turnos de min(8 h, 47 o 46 h / 6), un día de descanso, ausentismo de 2,3 % y segundo conductor en las 76 rutas de más de 8 h.
3. **Valor del pronóstico.** El plan óptimo depende del costo del pasajero perdido (cuantil crítico del vendedor de periódicos): puntual si vale menos de una tarifa, P60–P75 si vale 2 a 4 tarifas, P85 si vale 8. Con el P90 la MLP deja 5 % menos pasajeros sin atender y 7 % menos vehículos-día sobrantes que el SARIMA; en costo óptimo ahorra entre 6.500 y 14.300 M COP en el semestre. La red sí justifica su complejidad.
4. **Temporada alta (15–27 dic 2023).** +2.233 vehículos y +5.827 conductores frente a la semana normal (+68 % el día pico). Se recomienda flota propia solo para la base y, para el pico, una estrategia mixta por par: convenio en los 87 pares largos y arriendo en los 21 pares con varias vueltas diarias. Cuesta 4.063 M COP, frente a 4.803 con solo convenio y 10.251 con solo arriendo.

## Fundamentación matemática

[docs/fundamentacion_matematica.md](Modulo_1/docs/fundamentacion_matematica.md): ecuaciones de la GRU y del MLP; derivación de la L1 (Laplace) y de la pinball (Laplace asimétrica) desde la verosimilitud; por qué no Poisson ni binomial negativa; recalibración por tipo de día; definiciones de MASE, cobertura y pérdida cuantílica; modelo de flota y conductores; y el problema del vendedor de periódicos de la P3.

## Ejecución

Desde `Modulo_1/` (requiere `pip install -r ../requirements.txt`). Cada experimento se lanza con un solo comando y todos los parámetros se cambian desde `config/*.yaml` o con `--set`, sin editar código:

| Comando | Qué hace | Tiempo |
|---|---|---|
| `python main.py --modo demo` | Demo: entrena la GRU con la mejor configuración en 50 rutas y la compara con el ingenuo en prueba | ~70 s en CPU |
| `python main.py --modo completo --pasos evaluacion` | Métricas de todos los modelos, incluida la recalibración del P90 | ~1 min |
| `python main.py --modo completo --pasos negocio` | Preguntas P1–P4 y las 13 figuras, sin reentrenar | ~1 min |
| `python src/conocimiento/hipotesis.py` | Prueba de las hipótesis H1–H6 | ~5 s |
| `python main.py --modo completo` | Todo desde cero: referencia, búsqueda, 30 semillas, modelo final, evaluación y negocio | horas (GPU) |
| `python main.py --modo app` | Aplicación web: pronóstico, flota y conductores | — |

Ejemplos de cambios sin tocar código: `--set demo.familia=mlp`, `--set demo.config.lr=0.003`, `--set busqueda.intentos=20`; los parámetros operativos (capacidad, ocupación, jornada, costos, cuantil de planeación, recalibración) están en `config/operacion.yaml`.

## Figuras (`resultados/figuras/`)

| Figura | Contenido |
|---|---|
| f1 | Series de demanda de las rutas analizadas y del total |
| f2 | Descomposición MSTL (tendencia, estacionalidad semanal y anual) |
| f3 | Pronóstico frente a demanda real por ruta, con banda del P90 recalibrado, incluido el fin de año 2023 |
| f4 | Error según el horizonte (h = 1..30), por modelo |
| f5 | Flota y conductores por día en los 30 días pronosticados |
| f6 | Sensibilidad de la flota a la demanda y al parámetro operativo más influyente |
| f7 | Valor del pronóstico: pasajeros sin atender frente a vehículos-día sobrantes |
| f8 | Temporada alta frente a semana normal |
| f9 | Curvas de aprendizaje con la época de parada temprana |
| f10 | Diagrama de arquitectura (capas, dimensiones, activaciones, parámetros) |
| f11 | Resultados de la búsqueda de hiperparámetros (MAE de validación de cada configuración) |
| f12 | Comparación entre modelos: MAE y cobertura en las 30 semillas (cajas) |
| f13 | Cobertura del P90 por tipo de día, antes y después de la recalibración |

## Fuentes

- Superintendencia de Transporte. Operación de pasajeros y despacho de vehículos en la modalidad de transporte de pasajeros por carretera (conjunto eh75-8ah6). datos.gov.co. https://www.datos.gov.co/d/eh75-8ah6
- DANE. Codificación DIVIPOLA, municipios (conjunto gdxc-w37w). datos.gov.co. https://www.datos.gov.co/d/gdxc-w37w → `data/externos/divipola_dane.csv`
- Festivos: Código Sustantivo del Trabajo, art. 177, modificado por la Ley 51 de 1983 → `data/externos/festivos_colombia.csv`
- Receso escolar de octubre: Decreto 1373 de 2007. Demás recesos: calendario académico de cada secretaría de educación → `data/externos/temporadas_escolares.csv`
- Restricciones COVID-19: Ministerio de Salud y Protección Social, documentos administrativos COVID-19. https://www.minsalud.gov.co/salud/publica/PET/Paginas/Documentos-Administrativos-covid-19.aspx
- Parámetros operativos (`config/operacion.yaml`): Ley 769 de 2002, art. 2 (capacidad de microbús y buseta); Resolución 315 de 2013 del Ministerio de Transporte, art. 6 (segundo conductor en trayectos de más de 8 horas); Código Sustantivo del Trabajo, arts. 161 y 172; Ley 2101 de 2021 (reducción gradual de la jornada), https://www.funcionpublica.gov.co/eva/gestornormativo/norma.php?i=166506
