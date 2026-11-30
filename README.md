# RNA-Trabajo3-Series-de-tiempo-imagenes-recomendacion

## Modulo 1: ¿Cuantas personas viajan en 30 dias?

Eso hace que la empresa sepa cuantos vehivulos despachar y con cuantos conductores.

- Numero de registros: 
- Numero de variables:
- Periodo cubierto:
- Rutas analizadas:

- Significado citado e inconsistencias hayadas


## Tareas:
El dataset tomado tiene registros desde el año 2019 hasta el año 6202 pero esa es un dato quiza errado de la pagina 
                     desde                    hasta         n
0  2019-08-04T00:00:00.000  6202-04-13T00:00:00.000  49202812
   pág. 1: 2 filas, 8 s
  tipo_despacho         n        pax
0        ORIGEN  39124098  334120793
1      TRANSITO  10078714   86373986
   pág. 1: 1687 filas, 68 s
   pág. 1: 1687 filas, 19 s

pero no usaremos todo eso, solo los registros desde el año 2021 hasta el año 2024.
   
- Caso de uso: El pronostico lo usara la empresa transportadora para decidir cuantos vehiculos poner a disposicion y con cuantos condutores. Para el desarrollo del modelo iniciaremos el analisis desde un dia t, la informacion que usa para su entrenamiento es la disponible hasta ese dia, se usara para pronosticar la cantidad de pasajeros en cada ruta para los dias t+1 hasta t+30, para asi calcular flota y conductores.

- Construccion de las series:

- Analisis descriptivo: 