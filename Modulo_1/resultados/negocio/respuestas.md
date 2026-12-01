# Preguntas de negocio: resultados (generado por src/negocio/preguntas.py)

Selección de modelos por **MAE de validación** (ene-jun 2023); la prueba no elige nada.

| Modelo | MAE validación | MAE prueba |
|---|---|---|
| ingenuo | 127.2 | 108.4 |
| sarima | 94.3 | 100.9 |
| mlp | 79.4 | 80.0 |
| gru | 81.6 | 83.1 |

Mejor red: **mlp**. Mejor modelo de referencia: **sarima**. Cuantil alto de planeación: P90, recalibrado por tipo de día (src/recalibracion.py).

## P1. Flota

Fórmulas (ruta r, día d; D = demanda planeada):

- despachos(r,d) = ⌈ D(r,d) / (capacidad_r · ocupación objetivo) ⌉: cada despacho lleva como máximo las sillas de la clase de vehículo dominante en la ruta, llenas hasta la ocupación objetivo.
- vueltas_r = ⌊ ventana de operación_r / ciclo_r ⌋, con ciclo_r = 2 · (distancia_r · tortuosidad / velocidad + tiempo en terminal): cuántas idas y vueltas caben en el horario de despacho observado (si el ciclo no cabe, el vehículo tarda varios días por vuelta).
- vehículos(par,d) = ⌈ max(despachos ida, despachos regreso) / vueltas ⌉: el vehículo que sale de A hacia B regresa de B hacia A, así que el par comparte flota y manda el sentido más cargado.
- Flota del periodo = Σ_par max_d vehículos(par,d).

Horizonte: 2024-01-01 a 2024-01-30 (modelo final de mlp, entrenado con 2021-2023). Detalle por ruta y día en `p1_ruta_dia.csv`; por día en `p1_sistema_dia.csv`.

| Plan | Flota (vehículos) | Vehículos el día pico | Despachos por día (prom.) | Conductores (plantilla) |
|---|---|---|---|---|
| Pronóstico puntual | 3120 | 3084 | 2602 | 8121 |
| Cuantil 90 | 4960 | 4596 | 3950 | 12387 |

**Demanda ±10 %.** Si la demanda real es 10 % menor, la flota baja de 4960 a 4471 (-9.9 %); si es 10 % mayor, sube a 5449 (+9.9 %). La flota responde casi en proporción a la demanda (elasticidad cercana a 1); la pequeña diferencia viene de los redondeos hacia arriba (⌈·⌉): en rutas pequeñas un despacho parcialmente lleno ya exige un vehículo entero. Un error de ±10 % en el pronóstico es, por tanto, un error de unos ±489 vehículos.

**Parámetro operativo más influyente (±10 %):** capacidad (flota de 5492 a 4534), empatado con ocupacion: los dos solo entran como producto (cupo = capacidad × ocupación), así que su efecto es idéntico. Le siguen las horas de operación y la velocidad (vía las vueltas por día). Tabla completa en `p1_tornado.csv`.

**Validación de la fórmula con la operación real (prueba jul-dic 2023).** Con la demanda REAL, la fórmula produce 0.53 veces los despachos reportados. La ocupación observada fue 41% en la prueba y 36% en el entrenamiento, frente al 85% objetivo. La flota calculada corresponde a una operación más eficiente que la actual (despachos consolidados); si la empresa sigue operando con la ocupación observada, la flota sería 11703 vehículos y la plantilla 29140 conductores. Detalle por clase en `p1_validacion_capacidad.csv`.

## P2. Conductores

- Horas de conducción por par y día = max(despachos de los dos sentidos) × ciclo × (2 si el trayecto supera 8 h).
- Horas por turno = min(8 h, jornada semanal vigente / 6 días). La jornada semanal sigue la Ley 2101 de 2021 (47 h desde el 15-jul-2023, 46 h desde el 15-jul-2024).
- En servicio(d) = ⌈ horas / horas por turno ⌉; plantilla = ⌈ max_d en servicio × 7 / 6 / (1 − ausentismo) ⌉ (descanso de 1 día por semana, CST art. 172).

Plantilla con cuantil 90: **12387** conductores (2.50 por vehículo), con ausentismo 2.3%; con 6.6%: 12943. La razón conductores/vehículo es mayor que 1 porque un vehículo puede rodar más horas que una jornada (dos o más turnos), hay un día de descanso semanal y 76 rutas con trayecto > 8 h exigen segundo conductor (Resolución 315 de 2013, art. 6). Solo jornada ordinaria; las horas extra quedan como margen para imprevistos. Detalle en `p2_conductores_par.csv`.

## P3. Pronóstico puntual o cuantil alto (prueba jul-dic 2023, q90 recalibrado por tipo de día (src/recalibracion.py))

| Modelo | Plan | Pasajeros sin atender | % | Vehículos-día sobrantes | Vehículos-día planeados |
|---|---|---|---|---|---|
| sarima | puntual | 1,310,474 | 7.66 | 43,023 | 542,468 |
| sarima | 0.9 | 111,886 | 0.65 | 224,378 | 796,444 |
| mlp | puntual | 697,102 | 4.07 | 38,401 | 555,385 |
| mlp | 0.9 | 106,803 | 0.62 | 209,621 | 785,642 |

Costo de un vehículo-día sobrante: 0.5 M COP (vehículo + conductor). Costo de un pasajero sin atender: múltiplo × tarifa (múltiplo 1 = solo el ingreso perdido; > 1 agrega penalidad por servicio y reputación).

| Múltiplo | Modelo | Plan óptimo | Costo óptimo | Costo con puntual | Costo con q90 |
|---|---|---|---|---|---|
| 0.25 | sarima | 0.5 | 32,380.7 M COP | 34,963.6 M COP | 106,716.4 M COP |
| 0.25 | mlp | puntual | 25,891.1 M COP | 25,891.1 M COP | 99,723.6 M COP |
| 0.5 | sarima | 0.5 | 44,540.6 M COP | 49,706.5 M COP | 107,975.1 M COP |
| 0.5 | mlp | puntual | 33,733.4 M COP | 33,733.4 M COP | 100,925.1 M COP |
| 1.0 | sarima | 0.6 | 61,805.6 M COP | 79,192.1 M COP | 110,492.5 M COP |
| 1.0 | mlp | 0.5 | 48,725.7 M COP | 49,418.2 M COP | 103,328.2 M COP |
| 2.0 | sarima | 0.7 | 83,628.0 M COP | 138,163.5 M COP | 115,527.4 M COP |
| 2.0 | mlp | 0.6 | 69,294.4 M COP | 80,787.8 M COP | 108,134.3 M COP |
| 4.0 | sarima | 0.8 | 110,597.5 M COP | 256,106.1 M COP | 125,597.1 M COP |
| 4.0 | mlp | 0.75 | 97,437.2 M COP | 143,527.0 M COP | 117,746.6 M COP |
| 8.0 | sarima | 0.85 | 143,663.9 M COP | 491,991.5 M COP | 145,736.6 M COP |
| 8.0 | mlp | 0.85 | 133,576.2 M COP | 269,005.3 M COP | 136,971.1 M COP |

**¿Puntual o cuantil alto?** Depende del costo relativo de quedarse corto frente a sobrar. El nivel óptimo es el cuantil crítico del problema del vendedor de periódicos, τ* = c_corto / (c_corto + c_sobra): a mayor costo de un pasajero perdido, más alto el cuantil. Con la mlp, el plan óptimo es el pronóstico puntual con múltiplo 0.25; el pronóstico puntual con múltiplo 0.5; el P50 con múltiplo 1; el P60 con múltiplo 2; el P75 con múltiplo 4; el P85 con múltiplo 8. El pronóstico puntual solo conviene si un pasajero perdido vale menos de una tarifa. El P90 conviene cuando el pasajero perdido vale varias tarifas (reputación, obligación de servicio, contratos); con el P90 recalibrado se pierde menos del 1 % de los pasajeros a cambio de más vehículos-día sobrantes. Recomendación: usar el cuantil óptimo del múltiplo que la gerencia considere real, y el P90 como techo para temporadas.

**¿Justifica la red su complejidad?** Sí. Con el mismo plan (P90) la mlp deja 5,083 pasajeros menos sin atender que el sarima (-5 %) y 14,757 vehículos-día sobrantes menos (-7 %): mejora en los dos lados a la vez. En costo óptimo, el ahorro frente al sarima va de 6,489.6 M COP a 14,333.5 M COP en el semestre según el múltiplo. La mejora cuesta cómputo: 287,646 parámetros y 1.7 h de GPU (búsqueda + 30 semillas) frente a 1,187 parámetros y 3.0 h de CPU del sarima. Reentrenar el modelo final una vez al mes toma minutos, despreciable frente al ahorro.

## P4. Temporada alta

Decisión del 2023-11-27 (mlp, semilla representativa 15: la de MAE mediano entre las 30; P90 recalibrado por tipo de día (src/recalibracion.py)). Temporada: 2023-12-15 a 2023-12-27; semana normal de referencia: 2023-11-28 a 2023-12-04 (7 días; días con bandera de calendario: 2023-12-04).

- Vehículos el día pico: normal 3178, temporada 5328 (+68 %).
- Adicionales (por par, sin compartir entre pares): **2233 vehículos** y **5827 conductores** si la empresa los opera (propia o arrendada); con convenio no se necesitan conductores propios adicionales. Equivale a 11,748 vehículos-día y 12,008 despachos extra.

| Opción | Costo de cubrir la temporada | Conductores adicionales propios |
|---|---|---|
| Propia (vehículo y conductor pagados todo el año) | 540,488.3 M COP | 5827 |
| Arrendada (por día, conductores temporales) | 10,250.8 M COP | 5827 |
| Convenio (por despacho) | 4,803.2 M COP | 0 |
| **Mixta (la opción más barata en cada par)** | **4,063.1 M COP** | — |

Reparto de la estrategia mixta: arrendada: 21 pares, 265 vehículos, 4,873 despachos; convenio: 87 pares, 1968 vehículos, 7,135 despachos. Detalle en `p4_opciones_par.csv`.

**Recomendación.** Flota propia solo para la demanda base: un vehículo propio sale más barato que arrendar si se usa más de 213 días al año, y la temporada dura unas dos semanas. Para el pico, la estrategia mixta: convenio en los pares largos (el vehículo hace menos de una vuelta por día y pagar por despacho sale más barato) y arriendo donde un vehículo hace varias vueltas diarias. La conclusión depende de costos supuestos: el convenio deja de ser mejor que el arriendo, en promedio, si cuesta más de 0.9 M COP por despacho (supuesto actual: 0.4 M COP). Los convenios deben pactarse antes de la decisión de finales de noviembre, porque en temporada todas las empresas buscan vehículos.

## Limitaciones y cómo se incorporan

1. **Solo se registran los pasajeros que abordan en la terminal de origen.** Quien sube en la vía no aparece, así que la demanda y la flota quedan subestimadas en rutas con muchas paradas intermedias, y la ocupación observada es una cota inferior. La ocupación objetivo (menor que 100 %) deja sillas para esos pasajeros; con datos de recaudo en vía se podría corregir.
2. **El regreso es otra serie.** Cada sentido se pronostica por separado; en la flota el par (A→B, B→A) comparte vehículos, manda el sentido más cargado del día y el ciclo incluye ida y vuelta. Cuando los sentidos se desbalancean (salida o retorno de un puente), el sentido débil viaja con sillas vacías: es el costo real de reposicionar los vehículos.
3. **La demanda observada está limitada por la oferta.** Si no hubo sillas, el pasajero no aparece; en los picos el modelo aprende la oferta pasada y subestima. Por eso se planea con un cuantil alto recalibrado para temporadas. La ocupación observada promedio (41%) no indica saturación general, aunque sí puede haberla en días pico. Sin registros de pasajeros rechazados la demanda censurada no se puede corregir del todo.
4. **Supuestos sin norma.** La capacidad del BUS (40), los costos y el ausentismo alto (6,6 %) son supuestos marcados en `config/operacion.yaml`; su efecto se ve en el tornado y en el escenario de ocupación observada.
