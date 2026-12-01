# RNA-Trabajo3-Series-de-tiempo-imagenes-recomendacion

## Modulo 1: ¿Cuantas personas viajan en 30 dias?

Eso hace que la empresa sepa cuantos vehivulos despachar y con cuantos conductores.

- Numero de registros: 34.285.476 en los datos originales 2021–2023 (27.392.028 de tipo ORIGEN); 236.520 en la base final (216 rutas × 1.095 días)
- Numero de variables: 10 descargadas del conjunto; 22 en la base final (`data/base_demanda.csv`) pues se incluyen las variables exogenas
- Periodo cubierto: 2021 - 2023
- Rutas analizadas: 216 rutas origen–destino (108 pares en ambos sentidos), de 1.861 en los datos originales

- Significado citado e inconsistencias hayadas: Algo interesante que pasa es que los registros para el año 2024 son muy pocos, no se sabe aun la razon pero le enseña al modelo una caida por eso para la construccion de series de tiempo opte por retirarlos de la construccion de la base.

   > Aclaración (`src/conocimiento/cobertura_mensual.py` → `data/cobertura_mensual.csv`): en 2023 reportan entre 49 y 51 terminales por mes. En 2024, enero no tiene registros; de febrero a octubre reportan entre 1 y 3 terminales, en noviembre 5 y en diciembre 40. Diciembre de 2024 suma 153.444 pasajeros, 1,8 % de los de diciembre de 2023.

## Tareas:
   
1. Caso de uso: El pronostico lo usara la empresa transportadora para decidir cuantos vehiculos poner a disposicion y con cuantos condutores. Para el desarrollo del modelo iniciaremos el analisis desde un dia t, la informacion que usa para su entrenamiento es la disponible hasta ese dia, se usara para pronosticar la cantidad de pasajeros en cada ruta para los dias t+1 hasta t+30, para asi calcular flota y conductores.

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

4. Variables exógenas:

   `src/conocimiento/preparar_base.py` agrega a `data/base_demanda.csv` las columnas de calendario que calcula `src/conocimiento/variables_exogenas.py`. Se usan festivos, temporadas y eventos, y son exactamente las columnas de las hipótesis H1–H6. La información externa queda guardada en `data/externos/` con su fuente primaria (ver Fuentes). Todas se conocen más de 30 días antes de la decisión, salvo `restricciones_covid`: las restricciones se decretaban con pocos días de aviso, así que esa columna se usa solo en el análisis descriptivo de H6 y no es entrada de ningún modelo (ni de referencia ni red neuronal). La lista de entradas permitidas está en `src/comun.py`.

   | Información externa | Hipótesis | Columnas | Archivo |
   |---|---|---|---|
   | Calendario de festivos | H2 | `festivo`, `nombre_festivo`, `puente`, `puente_salida` (día hábil antes), `puente_retorno` (último día del puente) | `festivos_colombia.csv` |
   | Temporadas | H3, H4, H5 | `receso_escolar` (vale 0 dentro de `temporada_fin_anio` para no repetir el efecto), `miercoles_santo`, `jueves_santo`, `domingo_pascua`, `temporada_fin_anio` (15 dic – 15 ene), `navidad` (25 dic), `anio_nuevo` (1 ene) | `temporadas_escolares.csv` |
   | Eventos (solo análisis descriptivo) | H6 | `restricciones_covid` | `eventos.csv` |

   El día de la semana (`dia_semana`, H1) ya viene en la base, y la tendencia y la estacionalidad se obtienen de `fecha`. `pasajeros_modelo` no tiene vacíos; los modelos lo usan para construir los rezagos y `pasajeros` (solo días con `faltante = 0`) como objetivo.

5. Modelos de referencia:
 estacional ingenuo de 7 dias y SAMIRA (lineal). Resultados y metricas en /resultados.

6. Redes neuronales: MLP con ventanas de rezagos y GRU (`src/redes/`).

- Modelo global: una red para todas las rutas, con la ruta como embedding. Una red por ruta tendría unos 730 días de entrenamiento y multiplicaría por 216 la búsqueda y las 30 semillas; el modelo global además aprende de todas las rutas los efectos comunes (puentes, fin de año).
- Entradas iguales para las dos: ventana de L días de `pasajeros_modelo` escalado + calendario de esos días, calendario de los 30 días a pronosticar y la ruta. Salida directa de los 30 días. El MLP aplana la ventana; la GRU la recorre día a día.
- Escalado lineal por ruta (media y desviación solo con el entrenamiento) que se deshace antes de evaluar. Al ser lineal, el ingenuo y el SARIMA darían el mismo pronóstico con o sin él, así que no altera la comparación.
- Ventanas por ruta, sin mezclar rutas; todas las longitudes L se evalúan sobre las mismas fechas objetivo. Los días con `faltante = 1` no entran en la pérdida; los atípicos sí (muchos son puentes reales).
- Búsqueda: optimización bayesiana (Optuna, TPE) con el mismo presupuesto para las dos redes: mismo número de intentos, mismo muestreador, mismas épocas máximas y paciencia, mismos rangos en los hiperparámetros comunes y mismo criterio (MAE en validación, como el SARIMA). Solo cambian capas y unidades, propias de cada arquitectura.
- Final: la mejor configuración se reentrena con 30 semillas (entrenamiento + validación) y se evalúa una sola vez en prueba. Se reporta media, desviación, mejor y peor valor. El q90 se obtiene con los errores en validación, como en el ingenuo.
- Curva de aprendizaje y arquitectura: `curvas.py` repite una vez el entrenamiento de la mejor configuración (misma semilla de la búsqueda) y guarda la pérdida por época con la época de parada y las capas con sus dimensiones y parámetros. No cambia los resultados.
- Presupuesto, tiempo y parámetros entrenables de todos los modelos: `resultados/presupuesto.csv`.

Se ejecutan con `main.py` (ver Ejecución). Cada script también corre solo: `python busqueda.py gru`, `python semillas.py gru` (con `--rapido` se hace una prueba corta) y `python curvas.py gru`.

Salidas en `resultados/redes/`: `<familia>_busqueda.csv` (todas las configuraciones probadas), `<familia>_mejor.json`, `<familia>_semillas.csv` y `<familia>_resumen.csv` (30 semillas), `<familia>_predicciones.csv.gz`, `<familia>_margenes.csv.gz`, `<familia>_curva.csv` y `<familia>_arquitectura.csv`. Resultados: pendientes del entrenamiento en Kaggle.

7. Función de pérdida:
   - Pronóstico puntual con pérdida L1 (error absoluto) enmascarada: solo cuentan los días con `faltante = 0`. Minimizar la L1 equivale a la máxima verosimilitud bajo un error de Laplace, y su solución es la mediana condicional de los pasajeros.
   - Por qué no Poisson, aunque la variable es un conteo: Poisson supone varianza igual a la media, y en el entrenamiento la varianza es en mediana 36 veces la media (por ruta y día de la semana; entre 9 y 163 veces en el 80 % central). Con conteos de cientos de pasajeros (352 en promedio) la naturaleza discreta pesa poco y lo que domina es la sobredispersión y los picos de puentes; la L1 es robusta a esos picos y no supone una varianza.
   - Cuantil alto P90 = pronóstico + cuantil 0,9 de los errores en validación, por ruta y semana del horizonte (igual en el ingenuo y en las redes; en el SARIMA sale de su desviación de pronóstico). Se evalúa con la pérdida cuantílica (pinball), que es la generalización de la L1 a cualquier cuantil: con τ = 0,5 es la mitad de la L1.

8. Evaluación (`src/evaluacion/evaluar.py`, métricas en `src/comun.py`):
   - Particiones temporales y origen rodante cada 30 días con horizonte de 30 días (ver Partición).
   - MAE, RMSE, MASE, WAPE, cobertura del q90 y pérdida cuantílica, por ruta y agregados, y por bloque del horizonte (días 1–7, 8–14, 15–30) y por día h. MASE divide el error de cada ruta por el MAE del ingenuo de 7 días dentro del entrenamiento, así es comparable entre rutas de distinto tamaño.
   - Se calcula desde las predicciones guardadas, sin reentrenar. Las redes se resumen sobre las 30 semillas (media, desviación, mejor y peor). Resultados en `resultados/evaluacion/`.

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

## Fuentes

- Superintendencia de Transporte. Operación de pasajeros y despacho de vehículos en la modalidad de transporte de pasajeros por carretera (conjunto eh75-8ah6). datos.gov.co. https://www.datos.gov.co/d/eh75-8ah6
- DANE. Codificación DIVIPOLA, municipios (conjunto gdxc-w37w). datos.gov.co. https://www.datos.gov.co/d/gdxc-w37w → `data/externos/divipola_dane.csv`
- Festivos: Código Sustantivo del Trabajo, art. 177, modificado por la Ley 51 de 1983 → `data/externos/festivos_colombia.csv`
- Receso escolar de octubre: Decreto 1373 de 2007. Demás recesos: calendario académico de cada secretaría de educación → `data/externos/temporadas_escolares.csv`
- Restricciones COVID-19: Ministerio de Salud y Protección Social, documentos administrativos COVID-19. https://www.minsalud.gov.co/salud/publica/PET/Paginas/Documentos-Administrativos-covid-19.aspx
- Parámetros operativos (`config/operacion.yaml`): Ley 769 de 2002, art. 2 (capacidad de microbús y buseta); Resolución 315 de 2013 del Ministerio de Transporte, art. 6 (segundo conductor en trayectos de más de 8 horas); Código Sustantivo del Trabajo, arts. 161 y 172; Ley 2101 de 2021 (reducción gradual de la jornada), https://www.funcionpublica.gov.co/eva/gestornormativo/norma.php?i=166506
