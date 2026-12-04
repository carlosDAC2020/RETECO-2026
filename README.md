# RETECO — SemEval 2027, Task 1

Guía de trabajo para desarrollar un sistema que participe en las cinco subtareas de **RETECO (Reasoning-Oriented Retrieval)**. Este documento resume las reglas publicadas y propone un entorno y una ruta de implementación. **Última revisión de las fuentes: 9 de noviembre de 2026.**

Para entender visualmente la línea base actual, abre el [mapa interactivo de los cinco retos](docs/flujo_reteco.html).

La organización y configuración para las pruebas de búsqueda temporal con EmbeddingGemma están en [experimentos de la tarea 1a](experiments/task_1a/README.md).

## ¿De qué trata la tarea?

RETECO evalúa si un sistema puede encontrar documentos que **sustenten** una necesidad de información, no solo documentos con palabras parecidas. Reúne dos problemas:

1. **TEMPO — recuperación temporal:** una pregunta puede exigir comparar periodos, localizar un evento o explicar un cambio en una fecha específica. El documento debe ser relevante para el tema **y** para el tiempo requerido.
2. **RECOR — recuperación conversacional:** la pregunta actual puede depender de turnos anteriores, referencias como «eso» o «aquellos», y relaciones conceptuales que no aparecen literalmente en el texto.

Hay cinco subtareas. Se puede participar en una, varias o todas. Los datos oficiales están en inglés.

| Subtarea | Entrada | Salida esperada |
| --- | --- | --- |
| **1a. Temporal Retrieval** | Pregunta temporal completa y corpus del dominio | Lista ordenada de documentos para la pregunta |
| **1b. Step-wise Temporal Retrieval** | Pregunta descompuesta en pasos y corpus | Lista ordenada de documentos **por paso** |
| **2a. Conversational Retrieval** | Turno actual, historial de conversación y corpus | Lista ordenada de pasajes para el turno |
| **2b. Generation with Gold Passages** | Conversación y pasajes de apoyo suministrados por los organizadores | Respuesta coherente y fiel a esos pasajes |
| **2c. Full Conversational RAG** | Conversación y corpus, sin pasajes de apoyo suministrados | Ranking de pasajes y respuesta basada en los cinco primeros |

En 2c conviene producir un ranking de **al menos 10** pasajes para calcular nDCG@10; la respuesta se genera con los **cinco primeros**. La especificación final de envío de la plataforma se publicará antes de la evaluación. Véanse la [definición de la tarea](https://datascienceuibk.github.io/RETECO/task.html) y el [plan de evaluación](https://datascienceuibk.github.io/RETECO/evaluation.html).

## Fechas y estado

| Fecha | Hito |
| --- | --- |
| 8 de agosto de 2026 | Publicación de datos de muestra |
| 30 de agosto de 2026 | Publicación de *train* y *dev* |
| 25 de septiembre de 2026 | Versión **v1.1**: eliminación de documentos duplicados en Track 1 |
| 12 de octubre de 2026 | Apertura del registro de equipos, según la página principal |
| 10 de enero de 2027 | Apertura prevista de la evaluación con prueba oculta |
| **Por anunciar, no después del 31 de enero de 2027** | Cierre específico de RETECO |
| Febrero, marzo y abril de 2027 | Envío de artículos, notificación y versión final, respectivamente; meses **tentativos** |

La [página principal](https://datascienceuibk.github.io/RETECO/) ya muestra el [formulario de registro](https://forms.gle/7sKTneQsWDrkcU6JA). Algunas secciones de la [guía de participación](https://datascienceuibk.github.io/RETECO/participate.html) todavía dicen que el registro está pendiente; para cambios de fechas, plataforma y límites de envío hay que comprobar los anuncios oficiales. El [calendario](https://datascienceuibk.github.io/RETECO/timeline.html) indica que el cierre exacto de RETECO sigue pendiente.

## Datos y evaluación

La versión actual **v1.1** contiene **24 dominios** y **1.674.300 documentos**: 13 dominios de TEMPO y 11 de RECOR. La descarga publicada ocupa aproximadamente **3,2 GB**. Los corpus son completos por dominio y se usan tanto para *train* como para *dev*; lo que se divide son las preguntas o las conversaciones.

| Conjunto | Track 1 | Track 2 |
| --- | --- | --- |
| **Train** | 1.211 preguntas; 2.762 pasos | 496 conversaciones; 2.113 turnos objetivo |
| **Dev** | 519 preguntas; 1.214 pasos | 211 conversaciones; 858 turnos objetivo |

Los juicios de relevancia (*qrels*) de ambos conjuntos son públicos. La prueba de SemEval será **separada y oculta**: se publicarán las entradas, pero no sus etiquetas. Se recomienda desarrollar y ajustar con *train* y reservar *dev* para la comprobación final. Los ejemplos pequeños del sitio **solo incluyen pasajes positivos**; sirven para inspeccionar formatos, no para medir un buscador.

### Dos carpetas de datos, cinco subtareas

La descarga se organiza por **track y dominio**, no en cinco conjuntos independientes. En `data/reteco_v1_1/` hay 13 carpetas de dominio bajo `track1_tempo/` y 11 bajo `track2_recor/`. Cada dominio contiene su corpus completo y archivos de *train* y *dev*.

| Subtarea | Archivos de entrada dentro de cada dominio | Qué se reutiliza |
| --- | --- | --- |
| **1a** | `track1_tempo/<dominio>/examples_{train,dev}.jsonl` | `documents.jsonl` del mismo dominio |
| **1b** | `track1_tempo/<dominio>/steps_{train,dev}.jsonl` | El **mismo** `documents.jsonl`; cada pregunta contiene pasos |
| **2a** | `track2_recor/<dominio>/benchmark_{train,dev}.json` | `documents.jsonl` e historial de cada conversación |
| **2b** | El **mismo** `benchmark_{train,dev}.json` de Track 2 | Pasajes relevantes indicados por `gold_doc_ids` y buscados en `documents.jsonl` durante desarrollo |
| **2c** | El **mismo** `benchmark_{train,dev}.json` de Track 2 | `documents.jsonl`; el sistema recupera pasajes y genera la respuesta |

Por eso no aparecen carpetas `task_2b` o `task_2c`: esas subtareas cambian lo que debe **producir** el sistema, no el origen de las conversaciones. Los `qrels_*.txt` permiten evaluar la recuperación; los de 1b se llaman `qrels_steps_*.txt`. La carpeta `runs/baseline/` contiene solo los resultados de la prueba inicial en **IOTA** y **Drones**, mientras `data/reteco_v1_1/` sí contiene los **24 dominios**.

Para 1a, 1b, 2a y 2c, la métrica oficial de recuperación es **nDCG@10** con `pytrec_eval`, promediada primero dentro de cada dominio y luego entre dominios. En 1a y 1b se calcula sobre preguntas y pasos, respectivamente; en 2a y 2c, sobre turnos. Para 2b y 2c, la generación se informa por separado: exactitud, completitud, relevancia, coherencia conversacional y fidelidad a la evidencia. También se informan diagnósticos de cobertura temporal, profundidad de conversación y dominio.

Los rankings usan el formato TREC de seis columnas:

```text
query_id Q0 document_id rank score run_id
```

El identificador de consulta es `id` en 1a, `step_id` en 1b y `<conversation_id>_turn_<turn_id>` en 2a y 2c. Los resultados ausentes dentro de una subtarea enviada reciben cero; los IDs de documentos desconocidos se descartan. Para la recuperación oficial se usa **únicamente el corpus proporcionado por los organizadores**. Los modelos y APIs externos están permitidos si se declaran conforme a las reglas finales. No se deben usar patrones de los IDs de documentos como señal de relevancia: los organizadores advierten que esa correlación del conjunto público no se trasladará a la prueba.

Fuentes: [datos y formatos](https://datascienceuibk.github.io/RETECO/data.html), [evaluación](https://datascienceuibk.github.io/RETECO/evaluation.html), [muestras](https://datascienceuibk.github.io/RETECO/samples.html) y [participación](https://datascienceuibk.github.io/RETECO/participate.html).

## Propuesta de entorno para resolver las cinco subtareas

### Plataforma y almacenamiento

Usamos **Docker Desktop con backend Linux/WSL2**, **Python 3.12**, **JDK 21** y un entorno virtual `/opt/venv` gestionado con **uv** dentro de la imagen. Python y Java siguen las versiones documentadas por [Pyserini](https://github.com/castorini/pyserini/blob/master/docs/installation.md); [uv](https://docs.astral.sh/uv/guides/integration/docker/) acelera la resolución e instalación de paquetes Python. Las versiones probadas quedaron fijadas en [`docker/requirements.lock.txt`](docker/requirements.lock.txt). En el equipo anfitrión solo hacen falta Docker y Docker Compose; no hay que instalar Python, Java ni Conda fuera del contenedor.

El [archivo Compose](compose.yaml) monta el código de este proyecto desde la carpeta local y crea dos **volúmenes Docker con nombre**:

| Almacenamiento | Ruta en el contenedor | Propósito |
| --- | --- | --- |
| `reteco_data` | `/data` | Datos oficiales v1.1 e índices derivados |
| `hf_cache` | `/root/.cache/huggingface` | Caché de Hugging Face y modelos abiertos |
| Carpeta local del proyecto | `/workspace` | Código, configuraciones, copia de datos en `data/` y resultados en `runs/` |

El script descarga primero al volumen Linux y después copia los datos a `data/reteco_v1_1/` para inspeccionarlos desde Windows. La ruta usada por los experimentos es **`/data/reteco_v1_1`**, que evita leer el corpus grande a través del montaje de Windows. La copia local requiere otros 3,2 GB aproximadamente y está excluida de Git. **Los volúmenes con nombre no se trasladan automáticamente a la nube**: allí se puede volver a descargar la versión fijada `v1.1` en otro volumen o copiar la carpeta local. Los resultados y configuraciones se trasladan por separado. El código oficial se incorpora a la imagen con un commit fijo, sin modificar nuestro repositorio.

Para BM25 basta CPU. Docker Desktop tiene actualmente unos **8 GB de RAM asignados** en esta máquina; empezaremos por IOTA y Drones. La imagen instala **PyTorch para CPU** antes del *starter kit* para evitar descargar bibliotecas CUDA innecesarias. Los experimentos densos sobre todos los dominios o un generador local grande podrían necesitar más RAM o una GPU en una máquina de nube. El paquete opcional de embeddings y *reranking* está en [`docker/requirements-neural.txt`](docker/requirements-neural.txt). Antes de usar GPU habrá que elegir una versión de PyTorch/CUDA compatible con ese servidor; exponer una GPU al contenedor por sí solo no instala CUDA.

### Primer arranque (PowerShell, desde esta carpeta)

```powershell
docker compose build dev
docker compose run --rm dev bash scripts/download_data.sh
docker compose run --rm dev python scripts/verify_data.py /data/reteco_v1_1
```

La descarga y la copia local son **reanudables**: si se interrumpen, vuelve a ejecutar el segundo comando. El verificador comprueba archivos de los 13 dominios TEMPO y 11 RECOR en ambas ubicaciones. Para entrar en una terminal Linux con los mismos volúmenes:

```powershell
docker compose run --rm dev bash
```

El [starter kit oficial](https://github.com/DataScienceUIBK/RETECO/tree/main/starter_kit) proporciona BM25, evaluador y comprobador de formato. Para probar la instalación en un dominio de cada track:

```powershell
docker compose run --rm dev python /opt/RETECO/starter_kit/official_baseline.py --data /data/reteco_v1_1 --out /workspace/runs/baseline --track1 iota --track2 drones --splits train dev
```

**Verificado el 9 de noviembre de 2026:** la imagen se construyó, los datos se verificaron en ambas ubicaciones y el baseline terminó en los dos dominios. En `dev` obtuvo `nDCG@10 = 0.3309` para 1a/IOTA, `0.4195` para 1b/IOTA, `0.1695` para 2a/Drones con el turno solo y `0.2954` al añadir historial. El comprobador oficial validó `runs/baseline/track1_tempo/iota/run_1a_dev.trec` sin errores ni advertencias. El resumen completo está en `runs/baseline/summary.json` (ignorado por Git).

### Baseline en Hugging Face Jobs

El mismo baseline se puede ejecutar fuera del equipo local con [`scripts/hf_job.ps1`](scripts/hf_job.ps1). El script lee **solo `HF_TOKEN`** de `.env` y lanza un contenedor con Java 21, Python 3.12, uv y las dependencias fijadas en [`docker/requirements.lock.txt`](docker/requirements.lock.txt). Dentro del job se descarga el dataset público en su revisión `v1.1`, se verifica y se ejecuta el starter kit en el commit fijado. La generación 2b/2c usa un modelo abierto en otro job de Hugging Face, según lo acordado con el equipo; no se usa Gemini.

```powershell
.\scripts\hf_job.ps1 -Scope smoke -DryRun  # comprobar configuración
.\scripts\hf_job.ps1 -Scope smoke          # IOTA + Drones, train y dev
.\scripts\hf_job.ps1 -Scope full           # todos los 24 dominios
```

`smoke` usa `cpu-basic` con límite de 30 minutos; `full` usa `cpu-upgrade` con límite de 6 horas. A las tarifas publicadas por Hugging Face el 9 de noviembre de 2026, sus límites aproximados de **cómputo** son USD 0,005 y USD 0,18 respectivamente; el tiempo efectivo, almacenamiento y cualquier otra tarifa aplicable dependen de la cuenta. Revisa la [tarifa vigente](https://huggingface.co/docs/hub/jobs-pricing) antes de lanzar una corrida grande.

El lanzador sincroniza `scripts/`, `docker/` y `runs/cloud/` con el bucket privado `jobs-artifacts` de la cuenta. La salida de cada corrida queda en `runs/cloud/<etiqueta>/`: `baseline/summary.json`, rankings TREC, `manifest.json`, `python_packages.txt`, log y código de salida. **Al terminar el job, hay que bajar el bucket**; la CLI imprime la ruta exacta. Ejemplo:

```powershell
.\scripts\hf_job.ps1 -Action inspect -JobId CarlosAGDev/<job-id>
.\scripts\hf_job.ps1 -Action logs -JobId CarlosAGDev/<job-id>
.\scripts\hf_job.ps1 -Action sync -BucketUri hf://buckets/CarlosAGDev/jobs-artifacts/<ruta-cloud>
```

El script carga `HF_TOKEN` desde `.env` solo durante cada comando; no pegues su valor en la terminal ni en el repositorio. El almacenamiento en el bucket permite recuperar y comparar resultados al migrar de máquina. La corrida `smoke` cubre los baselines oficiales de recuperación **1a, 1b y 2a** en un dominio por track; el starter kit no incluye baselines completos de generación para **2b y 2c**.

Después de sincronizar el bucket, genera tablas por dominio, medias macro por subtarea y un informe breve:

```powershell
docker compose run --rm -T dev python scripts/analyze_baselines.py
# Salidas: runs/analysis/domain_metrics.csv, macro_metrics.csv y report.md
```

**Pruebas en nube del 9 de noviembre de 2026:** el job de IOTA y Drones [terminó correctamente](https://huggingface.co/jobs/CarlosAGDev/6af26dd7ab34849891a9dc25). Sus métricas y 11 archivos de salida coinciden exactamente con la corrida local. El [job de los 24 dominios](https://huggingface.co/jobs/CarlosAGDev/6af26e609737d9a9e08e6f7d) también **terminó** con código 0 tras unos 52 minutos. Su salida se descargó a `runs/cloud/bm25-full-20261110T010737Z/`: 13 dominios TEMPO, 11 RECOR, 96 rankings TREC no vacíos y `summary.json`. Dos rankings representativos pasaron el comprobador oficial sin errores ni advertencias. El [informe de análisis](runs/analysis/report.md) resume las medias macro por subtarea.

| Recuperación, `dev` | Dominios | nDCG@10 macro |
| --- | ---: | ---: |
| 1a, BM25 temporal | 13 | 0,1147 |
| 1b, BM25 por pasos | 13 | 0,1177 |
| 2a, BM25 turno solo | 11 | 0,1827 |
| 2a, BM25 con historial | 11 | 0,4379 |

Incluir el historial mejora `dev` en los **11 dominios RECOR** frente al turno solo. Es una observación de esta línea base, no un resultado de un sistema optimizado.

Para consultar de nuevo el job, sincronizar el bucket o regenerar el análisis:

```powershell
.\scripts\hf_job.ps1 -Action inspect -JobId CarlosAGDev/6af26e609737d9a9e08e6f7d
.\scripts\hf_job.ps1 -Action sync -BucketUri hf://buckets/CarlosAGDev/jobs-artifacts/cloud-4ef5643c
docker compose run --rm -T dev python scripts/analyze_baselines.py
```

### Código de referencia para 2b y 2c

El starter kit de RETECO **no contiene un generador ejecutable** para 2b ni un pipeline completo para 2c. El proyecto fuente [RECOR](https://github.com/RECOR-Benchmark/RECOR) sí publica `experiments/generation/generate_and_evaluate.py` con tres modos: `oracle` (pasajes *gold*, cercano a 2b), `retrieved` (pasajes recuperados, cercano a 2c) y `no_retrieval` (control sin documentos). Podemos descargar una versión fija y revisar sus opciones:

```powershell
docker compose run --rm dev bash scripts/fetch_recor.sh
docker compose run --rm dev python upstream/RECOR/experiments/generation/generate_and_evaluate.py --help
```

Ese script **no es una entrega lista para RETECO**: espera el diseño de archivos original de RECOR, cachés de recuperación de RECOR y un generador configurado. Los ejemplos publicados usan un servidor vLLM con Qwen2.5-14B o una API; la memoria local asignada a Docker no alcanza para ejecutar ese modelo de 14B tal como aparece en el ejemplo. Además, las métricas de generación del proyecto fuente no reemplazan el protocolo de RETECO. El flujo *oracle/retrieved* ya se adaptó para la primera muestra de `drones/dev`; los detalles del [job con Gemma 4](docs/generation_proposal.md) y los prompts están documentados para revisión.

**Línea base generativa inicial, aprobada y probada el 9 de noviembre de 2026:** [`google/gemma-4-E4B-it`](https://huggingface.co/google/gemma-4-E4B-it) corrió en una GPU L4 de Hugging Face con 38 turnos `drones/dev` para 2b (pasajes gold) y 38 para 2c (top 5 de BM25 con historial). El [job terminó](https://huggingface.co/jobs/CarlosAGDev/6af272889737d9a9e08e855d) con 76 respuestas y código 0; no se usó Gemini. Para reproducir, consultar, bajar y analizar:

```powershell
.\scripts\hf_generation_job.ps1 -DryRun
.\scripts\hf_generation_job.ps1
.\scripts\hf_job.ps1 -Action inspect -JobId CarlosAGDev/6af272889737d9a9e08e855d
.\scripts\hf_job.ps1 -Action sync -BucketUri hf://buckets/CarlosAGDev/jobs-artifacts/cloud-4118b84f
docker compose run --rm -T dev python scripts/analyze_generation.py --run-dir runs/cloud/gemma4-e4b-drones-20261110T012519Z --out runs/analysis/gemma4-e4b-drones-20261110T012519Z
```

El informe diagnóstico en `runs/analysis/gemma4-e4b-drones-20261110T012519Z/` comprueba conteos, longitudes, terminación y cobertura de pasajes gold. Es una **prueba de línea base**, no la evaluación oficial de calidad generativa; el juez de los organizadores se aplicará en su plataforma.

**Cobertura generativa completa de RECOR/dev, 10 de noviembre de 2026:** el [segundo job de Gemma 4 E4B](https://huggingface.co/jobs/CarlosAGDev/6af333559737d9a9e090c61a) terminó con estado `COMPLETED` tras 27 minutos de GPU L4. Su salida se sincronizó a `runs/cloud/gemma4-e4b-remaining-20261110T150750Z/`. Sumada a Drones, la línea base contiene **858 respuestas 2b y 858 respuestas 2c** en los 11 dominios. El [informe de generación](runs/analysis/generation_full/report.md) y `turn_review.csv` permiten revisar métricas diagnósticas y respuestas por turno. En 2c, el hit@5 macro de pasajes gold es **0,6134**; el F1 léxico de subsecuencia promedio por dominio es **0,2028** para 2b y **0,1913** para 2c. Este F1 **no es una métrica oficial**. Cuatro respuestas alcanzaron el límite de 256 tokens y podrían estar cortadas; tres turnos de Política tienen un ID gold ausente del corpus, por lo que 2b usó los pasajes disponibles. Estas siete incidencias están identificadas en el informe. La puntuación oficial de calidad generativa y el conjunto de prueba oculto siguen pendientes de la plataforma de los organizadores.

Para regenerar el análisis completo:

```powershell
docker compose run --rm -T dev python scripts/analyze_generation_full.py --pilot runs/cloud/gemma4-e4b-drones-20261110T012519Z --remaining runs/cloud/gemma4-e4b-remaining-20261110T150750Z --out runs/analysis/generation_full
```

Si se usa Pyserini directamente, hay [índices Lucene preconstruidos de los 13 dominios de Track 1 v1.1](https://github.com/castorini/pyserini/blob/master/docs/experiments-reteco-v1.1.md) para **1a**. No sustituyen los archivos de las demás subtareas. Para ampliar la imagen con librerías de modelos abiertos en CPU:

```powershell
$env:INSTALL_NEURAL = '1'
docker compose build dev
Remove-Item Env:INSTALL_NEURAL
```

Antes de llevarla a otro equipo conviene guardar `docker image inspect reteco-dev:local` y las configuraciones de cada experimento. La etiqueta de datos `v1.1`, el commit del starter kit, la versión de uv y las dependencias Python están fijadas en los archivos de Docker. Si se amplía el entorno, regenerar el archivo de versiones después de probar la nueva imagen.

### Organización propuesta del proyecto

```text
RETECO/
├── README.md
├── Dockerfile, compose.yaml # entorno reproducible
├── docker/                  # dependencias opcionales
├── scripts/                 # descarga y verificación de datos
├── configs/                 # versiones, semillas y parámetros por experimento
├── data/                    # copia local del corpus; el volumen es la copia de trabajo
├── src/
│   ├── data/                # lectores por dominio y validación de IDs
│   ├── retrieval/           # BM25, búsqueda densa, fusión y reranking
│   ├── queries/             # adaptadores temporal, por paso y conversacional
│   ├── generation/          # respuestas basadas en evidencia para 2b/2c
│   └── evaluation/          # exportación TREC/JSONL, scorer y análisis
├── runs/                    # rankings, respuestas, métricas y logs
└── notebooks/               # exploración, sin lógica crítica del sistema
```

Una sola capa de datos debe leer `documents.jsonl` por dominio, conservar los IDs originales y construir índices reutilizables. Sobre ella, cada subtarea necesita un adaptador de entrada y de salida:

| Subtarea | Estrategia inicial propuesta |
| --- | --- |
| **1a** | BM25 oficial; extraer referencias temporales de la pregunta; recuperar candidatos y reordenarlos por coincidencia de periodo y evidencia |
| **1b** | Usar cada `step_instruction` junto con la pregunta base; recuperar por paso y comprobar cobertura de los periodos |
| **2a** | Representar el turno con historial relevante o reescritura de la pregunta; comparar contra el *baseline* de turno solo |
| **2b** | Construir un prompt con historial y pasajes *gold*; generar una respuesta breve y verificar cada afirmación contra la evidencia |
| **2c** | Reutilizar el recuperador de 2a, reordenar candidatos, generar con los cinco primeros y exportar ranking más respuesta |

**Hipótesis de mejora:** combinar un primer recuperador lexical con recuperación semántica o *reranking*, y probar reescritura de consultas para tiempo y conversación. Son decisiones de diseño que deben medirse; no forman parte de la definición oficial de RETECO.

### Orden de trabajo recomendado

1. **Reproducir el baseline** en IOTA y Drones; validar lectura, IDs, formato y `nDCG@10` antes de ampliar dominios.
2. **Construir la interfaz común** de corpus, consultas, rankings y evaluación para 1a, 1b y 2a.
3. **Mejorar la recuperación temporal** de 1a/1b y analizar nDCG@10 y cobertura temporal por dominio.
4. **Mejorar la recuperación conversacional** de 2a con historial y reescritura; analizar por profundidad de turno.
5. **Añadir generación**: primero 2b con evidencia proporcionada, después 2c con los pasajes recuperados.
6. **Congelar configuración y medir en dev**. Guardar métricas, ejemplos de error, versiones de modelos, prompts y semillas. Validar cada archivo de envío con `format_checker.py`.
7. **Preparar el envío de prueba** cuando se publique el esquema definitivo de la plataforma y registrar el equipo si se va a competir.

## Enlaces oficiales

- [Sitio y anuncios de RETECO](https://datascienceuibk.github.io/RETECO/)
- [Definición de las cinco subtareas](https://datascienceuibk.github.io/RETECO/task.html)
- [Datos v1.1 en Hugging Face](https://huggingface.co/datasets/DataScience-UIBK/RETECO-SemEval2027)
- [Starter kit, baseline y comprobador](https://github.com/DataScienceUIBK/RETECO/tree/main/starter_kit)
- [Reglas y plan de evaluación](https://datascienceuibk.github.io/RETECO/evaluation.html)
- [Calendario](https://datascienceuibk.github.io/RETECO/timeline.html)
- [Guía de Pyserini para RETECO v1.1](https://github.com/castorini/pyserini/blob/master/docs/experiments-reteco-v1.1.md)
