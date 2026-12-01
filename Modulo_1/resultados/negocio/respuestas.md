# Preguntas de negocio: resultados (generado por src/negocio/preguntas.py)

Mejor red (MAE de prueba): **mlp**. Mejor modelo de referencia: **sarima**.
MAE de prueba: ingenuo 108.4, sarima 100.9, mlp 80.0, gru 83.1.

## P1. Flota

Horizonte: 2024-01-01 a 2024-01-30 (modelo final de mlp, entrenado con 2021-2023). Fórmulas en `src/negocio/flota.py`; detalle por ruta y día en `p1_ruta_dia.csv`.

| Plan | Flota (vehículos) | Vehículos el día pico | Despachos por día (prom.) | Conductores (plantilla) |
|---|---|---|---|---|
| Pronóstico puntual | 2061 | 2037 | 2602 | 8624 |
| Cuantil 90 | 2543 | 2414 | 3362 | 10515 |

Demanda −10 %: flota 2285; demanda +10 %: flota 2781 (base 2543).
Parámetro operativo más influyente (±10 %): **tortuosidad** (flota 2332 a 2883).

## P2. Conductores

Plantilla con cuantil 90: **10515** conductores (horas por turno = min(8 h, jornada semanal vigente / 6 días), descanso de 1 día por semana, ausentismo 8%). Rutas que exigen segundo conductor (trayecto > 8 h): 76. Detalle por par en `p2_conductores_par.csv`.

## P3. Pronóstico puntual o cuantil alto (prueba jul-dic 2023)

| Modelo | Plan | Pasajeros sin atender | % | Vehículos-día sobrantes |
|---|---|---|---|---|
| sarima | puntual | 1,310,474 | 7.66 | 30,827 |
| sarima | 0.9 | 239,774 | 1.40 | 133,956 |
| mlp | puntual | 697,102 | 4.07 | 27,238 |
| mlp | 0.9 | 164,793 | 0.96 | 119,012 |

Costo de un vehículo-día sobrante: 0.5 M COP (vehículo + conductor). Costo de un pasajero sin atender: múltiplo × tarifa.

| Múltiplo | Modelo | Plan óptimo | Costo óptimo | Costo puntual |
|---|---|---|---|---|
| 0.25 | sarima | 0.5 | 26,648.6 M COP | 29,231.5 M COP |
| 0.25 | mlp | puntual | 20,644.3 M COP | 20,644.3 M COP |
| 0.5 | sarima | 0.5 | 38,808.5 M COP | 43,974.4 M COP |
| 0.5 | mlp | puntual | 28,486.7 M COP | 28,486.7 M COP |
| 1.0 | sarima | 0.7 | 55,753.3 M COP | 73,460.0 M COP |
| 1.0 | mlp | 0.6 | 40,905.3 M COP | 44,171.5 M COP |
| 2.0 | sarima | 0.8 | 77,624.4 M COP | 132,431.4 M COP |
| 2.0 | mlp | 0.7 | 58,363.4 M COP | 75,541.1 M COP |
| 4.0 | sarima | 0.9 | 106,118.6 M COP | 250,374.0 M COP |
| 4.0 | mlp | 0.85 | 83,293.4 M COP | 138,280.3 M COP |
| 8.0 | sarima | 0.95 | 141,029.7 M COP | 486,259.3 M COP |
| 8.0 | mlp | 0.95 | 113,108.4 M COP | 263,758.6 M COP |

## P4. Temporada alta

Decisión del 2023-11-27 (mlp, semilla 15, cuantil 90). Temporada: 2023-12-15 a 2023-12-27; semana normal: 2023-11-28, 2023-11-29, 2023-11-30, 2023-12-01, 2023-12-02, 2023-12-03.

- Vehículos el día pico: normal 1736, temporada 2801.
- Adicionales (por par, sin compartir entre pares): **1037 vehículos** y **4331 conductores**; 4,601 vehículos-día y 6,411 despachos extra.
- Costo de cubrir la temporada: propia 134,379.8 M COP (se paga todo el año), arrendada 4,663.7 M COP, convenio 2,564.4 M COP. Más barata: **convenio**.
- Un vehículo propio sale más barato que arrendar solo si se usa más de 213 días al año.
