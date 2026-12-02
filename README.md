# RNA-Trabajo3-Series-de-tiempo-imagenes-recomendacion

## Estructura del repositorio

Una carpeta por módulo. Cada una trae sus datos procesados, sus modelos entrenados, sus resultados y el código que regenera las figuras.

| Carpeta | Módulo | Datos | Modelos entrenados | Figuras | Documentación |
|---|---|---|---|---|---|
| [Modulo_1/](Modulo_1/) | Series de tiempo: pasajeros por ruta en los próximos 30 días | `data/` | `resultados/redes/*_modelo.pt` | `resultados/figuras/` | [docs/fundamentacion_matematica.md](Modulo_1/docs/fundamentacion_matematica.md), [resultados/negocio/respuestas.md](Modulo_1/resultados/negocio/respuestas.md) |
| [Modulo_2/](Modulo_2/) | Clasificación de conducción distractiva (imágenes) | en Kaggle (ver [Modulo_2/README.md](Modulo_2/README.md)) | `resultados/m2_resnet18_modelo_s42.pt` | `figuras/` | [Modulo_2/README.md](Modulo_2/README.md), [informe](Modulo_2/informe_modulo2.md) |
| [Modulo_3/](Modulo_3/) | Recomendación de destinos de viaje | `datos/` | `modelos/` | `figuras/` y `resultados/fig_boxplot_ndcg10.png` | [Modulo_3/README.md](Modulo_3/README.md) |

`requirements.txt` (raíz) es el entorno de los dos módulos. `Modulo_1/requirements.txt` solo existe para desplegar la app del Módulo 1 en Streamlit Community Cloud.

## Instalación

Requiere **Python 3.12** (probado con 3.12.10). Desde la raíz del repositorio:

```bash
python -m venv .venv
# Windows:      .venv\Scripts\activate
# Linux / macOS: source .venv/bin/activate

# Opcional, sin GPU: torch de CPU (la versión de PyPI trae CUDA y pesa varios GB)
pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu

pip install -r requirements.txt
```

Todas las versiones de `requirements.txt` están fijadas (`==`): son las del entorno con el que se obtuvieron los resultados. La ejecución no necesita internet: los datos y los modelos ya están en el repositorio.

## Semillas aleatorias

| Módulo | Dónde se fijan | Valores |
|---|---|---|
| 1 | `fijar_semilla()` en `Modulo_1/src/redes/modelos.py` (NumPy, PyTorch y CUDA, con algoritmos deterministas); parámetros en `Modulo_1/config/modelos.yaml` | Búsqueda de hiperparámetros (Optuna TPE), modelo final y curvas: `busqueda.semilla = 0`. Reentrenamiento final: 30 semillas, de 0 a 29 (`semillas.n = 30`). Demo: `demo.semilla = 0`. El SARIMA y el ingenuo son deterministas. |
| 3 | `SEED = 42` en `Modulo_3/config.py`; `fijar_semilla()` en `Modulo_3/red_neuronal.py` (`random`, NumPy, PyTorch, cuDNN determinista) | Partición, SVD, red y t-SNE: 42. Las 30 corridas de `red_neuronal.py` y `comparar.py` usan las semillas 42 a 71. |

Las semillas se cambian sin editar código: en el Módulo 1 con `--set busqueda.semilla=…` o `--set semillas.n=…`; en el Módulo 3 con `python main.py --seed …`.

## Datos

La ejecución no depende de internet ni de APIs externas: los datos que usan los modelos están en el repositorio.

**Módulo 1** (`Modulo_1/data/`):

| Archivo | Qué es | Cómo se obtuvo |
|---|---|---|
| `mensual/AAAA-MM.csv.gz` | Datos originales, un CSV comprimido (gzip) por mes, 2021–2024 | Descargados de datos.gov.co (Superintendencia de Transporte, conjunto `eh75-8ah6`) con `data/data.py`, que usa la API SODA y necesita credenciales en un `.env` (`ID_SODA`, `SECRET_SODA`, `APP_SODA`) y los paquetes `requests` y `python-dotenv`, que no están en `requirements.txt` porque los modelos no los necesitan. Hoy el script descarga solo 2024; los meses de 2021–2023 se descargaron con su primera versión (commit `f576b89`). Se guardan comprimidos por el límite de tamaño de GitHub. |
| `base_demanda.csv` | **Base procesada que consumen los modelos**: 216 rutas × 1.095 días, 22 columnas | `python src/conocimiento/preparar_base.py` (desde `Modulo_1/`) a partir de `mensual/` y `externos/` |
| `externos/*.csv` | Festivos, temporadas escolares, eventos y DIVIPOLA | DIVIPOLA: DANE, datos.gov.co (`gdxc-w37w`). Festivos: Código Sustantivo del Trabajo, art. 177 (Ley 51 de 1983). Receso de octubre: Decreto 1373 de 2007; demás recesos: calendarios de las secretarías de educación. Restricciones COVID-19: documentos administrativos del Ministerio de Salud. Construidos a mano a partir de esas fuentes. |
| `cobertura_mensual.csv` | Terminales y días reportados por mes (justifica excluir 2024) | `python src/conocimiento/cobertura_mensual.py` |

**Módulo 3** (`Modulo_3/datos/`): los cuatro CSV del *Travel Recommendation Dataset* de Kaggle (Aman Mehra), sin modificar. El preprocesamiento se hace al ejecutar (`preprocesamiento.py`, `preparacion_datos.py`). Detalle en [Modulo_3/README.md](Modulo_3/README.md#datos).

## Modelos entrenados

La aplicación y las figuras cargan modelos ya guardados: no hace falta reentrenar nada.

| Módulo | Archivos | Lo genera |
|---|---|---|
| 1 | `Modulo_1/resultados/redes/{mlp,gru}_modelo.pt` (modelo final de cada red) | `python main.py --modo completo --pasos final` (solo si falta el `.pt`; `--reentrenar` para rehacerlo) |
| 1 | `Modulo_1/resultados/redes/{mlp,gru}_predicciones.csv.gz` y `_margenes.csv.gz` (30 semillas), `resultados/modelos_referencia/` (ingenuo y SARIMA) | `--pasos redes` y `--pasos referencia`. Las métricas, las figuras y las preguntas de negocio se calculan desde estas predicciones guardadas. |
| 3 | `Modulo_3/modelos/modelo_twotower_bpr.pt` (red, el que usa la app), `modelo_svd.joblib`, `popularidad_scores.joblib` | `python main.py --modelo todos` (desde `Modulo_3/`) |

## Ejecución

### Módulo 1: series de tiempo

Desde `Modulo_1/`, con el entorno activado. Cada experimento se lanza con un solo comando (`main.py`), y cualquier parámetro de `config/modelos.yaml` se cambia con `--set clave=valor` sin editar código. Los parámetros operativos (capacidad, ocupación, jornada, costos, cuantil de planeación, recalibración) están en `config/operacion.yaml`.

```
python main.py --modo {app,demo,completo} [--pasos {todo,referencia,redes,final,evaluacion,negocio}]
               [--set CLAVE=VALOR ...] [--config ARCHIVO] [--reentrenar]
```

| Comando | Qué hace | ¿Reentrena? | Tiempo |
|---|---|---|---|
| `python main.py --modo app` | Aplicación web (Streamlit): pronóstico, flota y conductores | No (si falta el `.pt` de la mejor red, lo entrena una vez) | — |
| `python main.py --modo demo` | Entrena la GRU con la mejor configuración en 50 rutas y la compara con el ingenuo en prueba | Sí, pequeña | ~70 s en CPU |
| `python main.py --modo completo --pasos evaluacion` | Métricas de todos los modelos, incluida la recalibración del P90 (`resultados/evaluacion/`) | No | ~1 min |
| `python main.py --modo completo --pasos negocio` | Preguntas P1–P4 (`resultados/negocio/respuestas.md`) y figuras f1–f13 | No | ~1 min |
| `python src/figura_particiones.py` | Figura f14 (particiones temporales) | No | segundos |
| `python src/conocimiento/hipotesis.py` | Prueba de las hipótesis H1–H6 (`resultados/descriptivo/`) | No | ~5 s |
| `python src/conocimiento/preparar_base.py` | Reconstruye `data/base_demanda.csv` desde `data/mensual/` | No | — |
| `python main.py --modo completo --pasos referencia` | Ingenuo estacional y SARIMA | Sí | — |
| `python main.py --modo completo --pasos redes` | Búsqueda bayesiana, 30 semillas y curvas de aprendizaje de la MLP y la GRU | Sí | horas (GPU; se corrió en Kaggle, `kaggle/`) |
| `python main.py --modo completo --pasos final` | Modelo final de cada red (`.pt`) | Solo si falta (o con `--reentrenar`) | minutos |
| `python main.py --modo completo` | Todo desde cero, en orden: referencia, redes, final, evaluación y negocio | Sí | horas (GPU) |

Ejemplos: `--set demo.familia=mlp`, `--set demo.config.lr=0.003`, `--set busqueda.intentos=20`, `--set semillas.n=30`. Cada script de `src/redes/` también corre solo: `python busqueda.py gru`, `python semillas.py gru` (con `--rapido`, prueba corta), `python curvas.py gru`.

**Para regenerar todas las figuras sin reentrenar:** `python main.py --modo completo --pasos negocio` y `python src/figura_particiones.py`.

### Módulo 3: recomendación

Desde `Modulo_3/`, con el entorno activado. Instrucciones completas en [Modulo_3/README.md](Modulo_3/README.md#ejecución).

| Comando | Qué hace | ¿Reentrena? |
|---|---|---|
| `streamlit run app_recomendacion.py` | Aplicación web | No |
| `python main.py --modelo {popularidad,svd,red_neuronal,todos} [--k 10] [--emb_dim 32] [--hidden_dim 64] [--dropout 0.25] [--lr 0.001] [--epochs 40] [--seed 42] [--buscar_hp]` | Entrena y evalúa los modelos con una semilla (~10 s en CPU con `todos`) y escribe `resultados/evaluacion_<modelo>_k<K>.csv` | Sí. **Sobrescribe `modelos/modelo_twotower_bpr.pt`** |
| `python red_neuronal.py` | Búsqueda de 6 configuraciones y 30 corridas de la red | Sí. **Sobrescribe `modelos/modelo_twotower_bpr.pt`** |
| `python comparar.py [--demo]` | 30 semillas de los tres modelos (5 con `--demo`) y `resultados/fig_boxplot_ndcg10.png` | Sí |
| `python analisis_descriptivo.py` | Análisis descriptivo (`resultados/analisis_descriptivo_*.csv`) | No |
| `python negocio.py` | Preguntas de negocio | No |
| `python arquitectura_diagrama.py` | Figura `fig0` | No |
| `python figuras_modulo3.py` | Figuras `fig1` a `fig6` | No |

**Para regenerar todas las figuras sin reentrenar:** `python arquitectura_diagrama.py` y `python figuras_modulo3.py`.

### Pendiente en el Módulo 3

Se verificó que todos los comandos de la tabla anterior corren en un entorno limpio con `requirements.txt` y que `main.py --modelo todos` reproduce el NDCG@10 de 0,0069 de la red. Falta lo siguiente para cumplir del todo con el repositorio reproducible y quedar al nivel del Módulo 1:

- [ ] **Un comando único para todo el módulo.** `main.py` solo entrena y evalúa los tres modelos con una semilla. La búsqueda, las 30 semillas, el análisis descriptivo, las preguntas de negocio y las figuras son seis scripts sueltos, sin un orden documentado. Añadir a `main.py` algo como `--pasos {descriptivo,modelos,busqueda,semillas,negocio,figuras,todo}`.
- [ ] **No sobrescribir el modelo guardado sin pedirlo.** `python main.py --modelo red_neuronal` (o `todos`) y `python red_neuronal.py` reemplazan `modelos/modelo_twotower_bpr.pt`, el modelo que usan la app y las figuras. Guardar solo si falta, o con una bandera explícita como `--reentrenar`.
- [ ] **Hiperparámetros fuera del código.** Los de `red_neuronal.py`, `comparar.py` y `negocio.py` (las 6 configuraciones, número de semillas, negativos, CTR y CVR de la campaña…) son constantes en el código. Pasarlos a un archivo de configuración o a argumentos de la CLI.
- [ ] **Archivos duplicados.** `modelos/modelo_twotower_emb32_lr0.001.pt` es otra copia del modelo canónico (7 MB) y nada la carga. Sobra.
- [ ] **Versiones.** `Modulo_3/requirements.txt` deja `streamlit>=1.50` sin fijar y pide `pandas==3.1.2`, distinto del entorno verificado (3.1.1). Borrarlo y usar el `requirements.txt` de la raíz, o fijarlo con las mismas versiones.
- [ ] **Procedencia de los datos.** Documentar en `Modulo_3/README.md` la fecha de descarga y la versión del dataset de Kaggle, y que los CSV de `datos/` son los originales sin modificar.
- [ ] **Figuras en una sola carpeta.** `fig_boxplot_ndcg10.png` se guarda en `resultados/` y las demás en `figuras/`.
- [ ] **Historial de commits.** El módulo entró en un solo commit («Add files via upload»). De aquí en adelante, cada cambio en su propio commit con un mensaje descriptivo.

