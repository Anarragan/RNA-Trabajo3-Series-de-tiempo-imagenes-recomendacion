# RNA-Trabajo3-Series-de-tiempo-imagenes-recomendacion

## Modulo 1: ¿Cuantas personas viajan en 30 dias?

Eso hace que la empresa sepa cuantos vehivulos despachar y con cuantos conductores.

- Numero de registros: 34.285.476 en los datos originales 2021–2023 (27.392.028 de tipo ORIGEN); 245.280 en la base final (224 rutas × 1.095 días)
- Numero de variables: 10 descargadas del conjunto; 39 en la base final (`data/base_demanda.csv`) pues se incluyen las variables exogenas
- Periodo cubierto: 2021 - 2023
- Rutas analizadas: 224 rutas origen–destino (112 pares en ambos sentidos), de 1.861 en los datos originales

- Significado citado e inconsistencias hayadas: Algo interesante que pasa es que los registros para el año 2024 son muy pocos, no se sabe aun la razon pero le enseña al modelo una caida por eso para la construccion de series de tiempo opte por retirarlos de la construccion de la base.

   > Aclaración (`src/cobertura_mensual.py` → `data/cobertura_mensual.csv`): en 2023 reportan entre 49 y 51 terminales por mes. En 2024, enero no tiene registros; de febrero a octubre reportan entre 1 y 3 terminales, en noviembre 5 y en diciembre 40. Diciembre de 2024 suma 153.444 pasajeros, 1,8 % de los de diciembre de 2023.

## Tareas:
   
- Caso de uso: El pronostico lo usara la empresa transportadora para decidir cuantos vehiculos poner a disposicion y con cuantos condutores. Para el desarrollo del modelo iniciaremos el analisis desde un dia t, la informacion que usa para su entrenamiento es la disponible hasta ese dia, se usara para pronosticar la cantidad de pasajeros en cada ruta para los dias t+1 hasta t+30, para asi calcular flota y conductores.

- Construccion de las series de tiempo:
   - Variable objetivo: y(r, d) = pasajeros que abordan en ORIGEN, en la ruta r, el día d. Cada sentido es una ruta distinta !!!!! TRANSITO se analiza aparte !!!!.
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
   Rutas en la base final	224
   Registros en la base final	245.280
   Días faltantes	8.313
   Valores atípicos detectados	22.763

- Análisis descriptivo: hipótesis

   Se evalúan por ruta con datos de enero de 2021 a junio de 2023; julio a diciembre de 2023 se reserva para la prueba.

   | Id | Hipótesis: la demanda... | Se compara con |
   |---|---|---|
   | H1 | es mayor viernes y domingo que martes y miércoles | los demás días de semanas normales |
   | H2 | sube viernes, sábado y lunes de puente | los mismos días de semanas normales cercanas |
   | H3 | sube en los recesos escolares | días normales del mismo año |
   | H4 | sube miércoles santo, jueves santo y domingo de Pascua | los mismos días de semanas normales cercanas |
   | H5 | sube del 15 de diciembre al 15 de enero, salvo el 25 y el 1 | días normales cercanos a la temporada |
   | H6 | crece en 2022 y se estabiliza en el primer semestre de 2023 | los mismos meses del año anterior |

   **Criterio:** H1 a H5 se confirman si la mediana sube al menos 10 % frente a días del mismo tipo y se repite en cada año disponible. H6 se confirma si el crecimiento es de al menos 10 % en 2022 y menor de 10 % en valor absoluto en 2023, excluyendo los meses del paro. Si solo se cumple en parte, el resultado es parcial.

   **Tendencia y estacionalidad:** mediana móvil de 28 días, perfiles por día y mes, y descomposición semanal y anual.

   **Limitaciones:** paro de 2021, pandemia, fallas de reporte y demanda limitada por la oferta.

- Variables exógenas:

   `preparar_base.py` agrega a `data/base_demanda.csv` las columnas de calendario que calcula `src/variables_exogenas.py`. La información externa queda guardada en `data/externos/` (festivos, recesos escolares y eventos). Todas las columnas se conocen 30 días antes, salvo `paro_2021` y `restricciones_covid`, que solo marcan el pasado y valen 0 en el periodo de prueba.

   | Hipótesis | Columnas |
   |---|---|
   | H1 | `dia_semana`, `fin_de_semana` |
   | H2 | `festivo`, `puente`, `puente_salida`, `puente_retorno`, `puente_post`, `dias_a_festivo`, `dias_desde_festivo` |
   | H3 | `receso_escolar`, `receso_semana_santa`, `receso_mitad_de_anio`, `receso_octubre`, `receso_fin_de_anio` |
   | H4 | `semana_santa`, `miercoles_santo`, `jueves_santo`, `viernes_santo`, `domingo_pascua` |
   | H5 | `temporada_fin_anio`, `navidad`, `anio_nuevo` |
   | H6 | `tendencia`, `paro_2021`, `restricciones_covid` |
   | otras | `mes`, `sen_anual`, `cos_anual`, `dia_pago`, `eleccion` |


* para el calculo de flota y vueltas es donde tenemos en cuenta el doble sentido de las rutas *

## Fuentes

- Superintendencia de Transporte. Operación de pasajeros y despacho de vehículos en la modalidad de transporte de pasajeros por carretera (conjunto eh75-8ah6). datos.gov.co. https://www.datos.gov.co/d/eh75-8ah6
- DANE. Codificación DIVIPOLA, municipios (conjunto gdxc-w37w). datos.gov.co. https://www.datos.gov.co/d/gdxc-w37w → `data/externos/divipola_dane.csv`
- Festivos: Código Sustantivo del Trabajo, art. 177, modificado por la Ley 51 de 1983 → `data/externos/festivos_colombia.csv`
- Receso escolar de octubre: Decreto 1373 de 2007. Demás recesos: calendario académico de cada secretaría de educación → `data/externos/temporadas_escolares.csv`
- Elecciones: Registraduría Nacional del Estado Civil, calendarios electorales 2022 y 2023 → `data/externos/eventos.csv`
- Paro nacional 2021: ONU Derechos Humanos Colombia. El Paro Nacional 2021: lecciones aprendidas para el ejercicio del derecho de reunión pacífica en Colombia. https://www.hchr.org.co/documentos/el-paro-nacional-2021-lecciones-aprendidas-para-el-ejercicio-del-derecho-de-reunion-pacifica-en-colombia/
- Restricciones COVID-19: Ministerio de Salud y Protección Social, documentos administrativos COVID-19. https://www.minsalud.gov.co/salud/publica/PET/Paginas/Documentos-Administrativos-covid-19.aspx
- Parámetros operativos (`config/operacion.yaml`): Ley 769 de 2002, art. 2 (capacidad de microbús y buseta); Resolución 315 de 2013 del Ministerio de Transporte, art. 6 (segundo conductor en trayectos de más de 8 horas); Código Sustantivo del Trabajo, arts. 161 y 172; Ley 2101 de 2021 (reducción gradual de la jornada), https://www.funcionpublica.gov.co/eva/gestornormativo/norma.php?i=166506
