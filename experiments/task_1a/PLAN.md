# Tarea 1a: investigación y plan de implementación

Actualizado el 10 de noviembre de 2026. Este archivo permite retomar el trabajo sin depender de la conversación. La [guía de la carpeta](README.md) describe las rutas y comandos; la idea original del equipo está en `../../_notas/tarea 1a.md`.

## Objetivo y línea base

Recuperar y ordenar documentos que ayuden a responder una consulta del dominio y satisfagan su necesidad temporal. Se busca sobre el corpus completo del dominio. En los datos públicos una consulta tiene `id`, `query`, `gold_ids` y `gold_answers`; cada documento TEMPO tiene `id` y `content`. Los gold y qrels se usan para evaluar, no para construir la consulta o elegir documentos durante la búsqueda. Las fechas pueden aparecer dentro del texto; no hay un campo separado de fecha en el esquema inspeccionado.

El BM25 del starter kit usa analizador Lucene, `LuceneBM25Model` de Gensim con k1=0,9 y b=0,4. La media macro de **nDCG@10 en dev para los 13 dominios es 0,1147**. Resultados y rankings originales: `runs/cloud/bm25-full-20261110T010737Z/baseline/`; resumen `runs/analysis/report.md`. Esa es la referencia para las comparaciones, no una puntuación del test oculto.

## Hipótesis y propuestas

1. **Recuperación semántica:** el equipo eligió `google/embeddinggemma-300m`, revisión `57c266a740f537b4dc058e1b0cda161fd15afa75`. Puede recuperar documentos relacionados que usan otras palabras. Es una hipótesis: no se ha medido para 1a. La configuración fija 768 dimensiones, normalización L2, similitud coseno y los prefijos de recuperación de consulta y documento publicados en la [ficha del modelo](https://huggingface.co/google/embeddinggemma-300m).
2. **Recuperación híbrida:** combinar candidatos y rankings de BM25 y EmbeddingGemma; una opción inicial es fusión por rangos (RRF). Mantener cada sistema como control permite ver qué aporta cada uno. RRF y sus parámetros aún no se han elegido ni implementado.
3. **Relación temporal:** estudiar fechas, intervalos, eventos y expresiones relativas en los candidatos; después experimentar con señales temporales y/o un cross-encoder que reordene consulta y documento. Detectar una fecha no prueba que corresponda al evento preguntado. Evitar filtrar de forma rígida un documento solo por carecer de fecha explícita.
4. **Extracción temporal:** HeidelTime o SUTime son posibles herramientas de etiquetado y normalización, no soluciones infalibles de razonamiento temporal. HeidelTime usa reglas; las fechas relativas suelen necesitar una referencia temporal que puede no existir en el corpus. El uso de NLI temporal o un modelo de lenguaje es otra hipótesis, aún sin modelo ni evaluación seleccionados. Ver [HeidelTime](https://github.com/HeidelTime/heideltime) y [su artículo](https://aclanthology.org/S10-1071/).

## Fragmentación y longitudes

EmbeddingGemma admite hasta **2048 tokens por entrada**, incluidos prefijos y tokens especiales. El fragmentador `scripts/task_1a_chunking.py` implementa una propuesta inicial de 512 tokens con 64 de solapamiento, conserva `doc_id` y offsets y comprueba el límite real de cada fragmento. Pasó una prueba sintética de cobertura, solapamiento y límite; aún no se ha evaluado la calidad de recuperación. La configuración propone agregar los puntajes de fragmentos con el máximo y devolver una única vez el ID original del documento. Investigar el posible sesgo hacia documentos con muchos fragmentos y el costo antes de indexar el corpus completo.

La auditoría completa con el tokenizador fijado abarcó los **13 dominios y 1.167.159 documentos**. **26.515 documentos (2,27 %) superan 2048 tokens**, contando prefijo y tokens especiales. El máximo global es **4.346.378 tokens**, en `bitcoin/113938_43fd3709cb82d9aa_1.txt`; contiene un historial muy extenso de cambios del kernel. Las medianas de los dominios se sitúan entre 155 y 262 tokens. History concentra 11.946 documentos que superan el límite. Los resultados están en `runs/cloud/audit-1a-20261111T005222Z/summary.json` y `lengths/`.

También hay **8 consultas por encima de 2048 tokens**: 5 en train (1 Economics y 4 History) y 3 en dev (2 History y 1 HSM). La más larga tiene 3513 tokens incluyendo prefijo. Hay que definir y probar una política específica para consultas largas; fragmentar los documentos por sí solo no resuelve este problema. Los informes contienen máximos por dominio y split, no los IDs de esas consultas.

## Auditoría en Hugging Face

Job [audit-1a-20261111T005222Z](https://huggingface.co/jobs/CarlosAGDev/6af3bc62ab34849891ad795e), ID `CarlosAGDev/6af3bc62ab34849891ad795e`: **COMPLETED**, código de salida 0, con 15 minutos y 17 segundos de ejecución en `cpu-upgrade`. Reutilizó cinco informes locales y contó los ocho dominios restantes; su salida se sincronizó y se verificaron los 13 archivos y la suma de conteos. El sufijo del nombre usa UTC.

```powershell
.\scripts\hf_job.ps1 -Action inspect -JobId CarlosAGDev/6af3bc62ab34849891ad795e
.\scripts\hf_job.ps1 -Action logs -JobId CarlosAGDev/6af3bc62ab34849891ad795e
.\scripts\hf_job.ps1 -Action sync -BucketUri hf://buckets/CarlosAGDev/jobs-artifacts/cloud-2e634d0e
```

Resultados descargados: `runs/cloud/audit-1a-20261111T005222Z/exit_code.txt`, `summary.json`, `lengths/` y log. Falta estimar número y costo de fragmentos con varias ventanas antes de decidir la indexación. El job y sus archivos se prepararon mediante `scripts/hf_audit_1a.ps1`, `scripts/cloud_audit_1a.sh` y `scripts/audit_1a_lengths.py`.

## Job de análisis de fragmentación

El [job de fragmentación](https://huggingface.co/jobs/CarlosAGDev/6af3c535ab34849891ad8dac), ID `CarlosAGDev/6af3c535ab34849891ad8dac`, terminó con estado **COMPLETED**, código 0, y se sincronizó. Usó CPU Upgrade durante 18 minutos y 12 segundos. Cuenta ventanas 512/64 y 1024/128 por dominio y genera opciones revisables para consultas de más de 2048 tokens. Calcula los conteos por longitud de tokens y verifica fragmentos realmente construidos en una muestra por dominio; no genera embeddings ni mide recuperación.

En 1.167.159 documentos, 512/64 produce **2.054.486 fragmentos** (167.253 documentos divididos) y 1024/128 produce **1.539.239** (57.097 divididos): 515.247 fragmentos menos, aproximadamente 25,1 %. El documento más extenso produciría respectivamente 9.702 o 4.851. No se ha decidido cuál recupera mejor y los conteos no predicen por sí solos el tiempo o costo de GPU. Todas las 26 verificaciones muestrales (dos por dominio) respetaron el límite de 2048. Las ocho consultas largas se prepararon tanto en ventanas 1024/128 como con un recorte inicial de hasta 1900 tokens; usar ventanas conserva texto pero puede separar relaciones, y recortar puede eliminar información. Comparar con rankings y métricas antes de elegir.

Resultados descargados en `runs/cloud_chunks_1a/chunks-1a-20261111T013022Z/`: `summary.json` y `long_query_review.jsonl`. Prueba local de IOTA: 9.680 documentos, 20.235 fragmentos con 512/64 y 14.264 con 1024/128. Comandos para volver a consultar y sincronizar:

```powershell
.\scripts\hf_job.ps1 -Action inspect -JobId CarlosAGDev/6af3c535ab34849891ad8dac
.\scripts\hf_job.ps1 -Action logs -JobId CarlosAGDev/6af3c535ab34849891ad8dac
docker compose run --rm -T dev hf buckets sync hf://buckets/CarlosAGDev/jobs-artifacts/cloud_chunks_1a-0c490238 /workspace/runs/cloud_chunks_1a
```

La sincronización utiliza el acceso configurado de Hugging Face; si requiere el token de `.env`, cargarlo en el entorno sin imprimirlo, tal como hace `scripts/hf_job.ps1`. Verificar código de salida y resultados antes de afirmar que el job terminó. El ID del documento se conserva como metadato de cada fragmento y para devolver el ID original; no se usa como señal de búsqueda ni como texto de entrada del modelo.

## Acceso y entorno del modelo

La cuenta accedió a la configuración y al tokenizador de la revisión fijada con su token. La descarga local de los pesos se interrumpió al trasladar el análisis a la nube: **no se ha confirmado la carga de los pesos ni una inferencia real**. El entorno local de prueba en `/data/experiments/task_1a/venv` tiene `sentence-transformers==5.2.3` y depende de la imagen Docker base; se verificó su importación con `PYTHONPATH=/opt/venv/lib/python3.12/site-packages`, pero no es todavía un entorno portátil congelado. Antes de un experimento de embeddings, fijar y verificar dependencias, comprobar el acceso y realizar una inferencia pequeña. No colocar credenciales en este directorio.

## Piloto de embeddings en GPU

Job [embedding-1a-20261111T015431Z](https://huggingface.co/jobs/CarlosAGDev/6af3cae09737d9a9e0925937), ID `CarlosAGDev/6af3cae09737d9a9e0925937`: **COMPLETED**, código 0, 19 minutos y 8 segundos de GPU L4. Comparó fragmentos 512/64 y 1024/128 con EmbeddingGemma sobre el corpus completo de IOTA (train y dev), agregando cada documento con el máximo de similitud de sus fragmentos y generando rankings y nDCG@10/Recall@10 comparables con BM25 en ese dominio. Salidas descargadas en `runs/cloud_embedding_pilot_1a/embedding-1a-20261111T015431Z/`.

| IOTA | Train nDCG@10 (7 consultas) | Dev nDCG@10 (3 consultas) | Dev Recall@10 |
| --- | ---: | ---: | ---: |
| BM25 | 0,1563 | 0,3309 | 0,3889 |
| EmbeddingGemma 512/64 | 0,2512 | 0,6554 | 0,7500 |
| EmbeddingGemma 1024/128 | 0,2695 | 0,7660 | 0,7500 |

Se verificaron 9.680 documentos y 20.235 / 14.264 fragmentos, 100 IDs únicos por consulta y se recalculó nDCG@10 con `pytrec_eval` desde los archivos TREC. La fase 512 tardó 485,77 s y la 1024 502,88 s: menos fragmentos no se tradujo en menos tiempo en esta prueba. La muestra dev tiene solo **tres preguntas**; no extrapolar al conjunto de 13 dominios ni concluir que un tamaño es universalmente mejor. Los dos resultados de embeddings son búsqueda densa sola, sin fusión híbrida ni reordenamiento temporal.

Además, examinó las ocho consultas largas de Economics, History y HSM con dos estrategias: recorte inicial de hasta 1900 tokens y ventanas 1024/128, agregadas por similitud máxima. Para cada consulta usó solamente los diez primeros candidatos de BM25 en su propio dominio y procesó como máximo los 24 primeros fragmentos de cada candidato. Por ello es un **diagnóstico sobre un conjunto de candidatos**, no una evaluación de recuperación sobre el corpus completo; la evidencia ausente del top 10 no puede ser recuperada. En **7 de las 8** consultas no había ningún documento gold en los diez candidatos, así que no es posible comparar con sentido las estrategias de consulta en esos casos. La única con gold fue HSM/dev: el recorte obtuvo nDCG@10 1,0 y las ventanas 0,6309 con ambas configuraciones de documentos; una consulta no permite elegir una estrategia general. Revisar también la limitación de 24 fragmentos antes de interpretar esas cifras.

El documento extremo de Bitcoin se comprobó tomando únicamente sus fragmentos inicial, central y final de cada estrategia: los seis generaron vectores finitos de 768 dimensiones; no se codificó entero ni se evaluó su relevancia. No se guardaron los embeddings; sí rankings, métricas, diagnósticos, configuración y dependencias. Próxima prueba: ampliar a varios dominios y construir candidatos de las consultas largas sin filtrar usando gold, asegurando suficiente cobertura; comparar ventana y recorte de forma controlada. Optimizar lotes entre documentos y perfilar CPU/GPU antes de una corrida grande.

Preparación local y resultados verificados: sintaxis, `--dry-run`, las ocho consultas y sus rankings BM25, nDCG@10 de IOTA BM25 y recálculo de métricas del piloto desde los archivos TREC. Scripts: `scripts/embedding_pilot_1a.py`, `scripts/cloud_embedding_pilot_1a.sh`, `scripts/hf_embedding_pilot_1a.ps1`.

```powershell
.\scripts\hf_job.ps1 -Action inspect -JobId CarlosAGDev/6af3cae09737d9a9e0925937
.\scripts\hf_job.ps1 -Action logs -JobId CarlosAGDev/6af3cae09737d9a9e0925937
```

Salida en `hf://buckets/CarlosAGDev/jobs-artifacts/cloud_embedding_pilot_1a-74e43542`, para sincronizar a `/workspace/runs/cloud_embedding_pilot_1a` usando `HF_TOKEN` del entorno sin imprimirlo.

## Ampliación a Economics e History

El [benchmark de lotes](https://huggingface.co/jobs/CarlosAGDev/6af3d726ab34849891adb585) terminó con código 0. Muestras reproducibles de 256 documentos de Economics y 256 de History, con tope de 24 fragmentos por documento, mostraron que agrupar fragmentos de varios documentos en lotes de 8 fue entre **1,81 y 3,66 veces más rápido** que el procesamiento anterior; en estas muestras los lotes de 16 fueron más lentos. Los top 10 coincidieron en las cuatro comparaciones de la consulta de referencia, pero la precisión bfloat16 produjo diferencias máximas de puntuación de aproximadamente 0,002–0,0032, de modo que esto no garantiza rankings idénticos en todos los casos. Las muestras con límite no estiman exactamente documentos completos muy largos ni el costo adicional de evaluar todas las consultas de History.

`scripts/task_1a_batched.py` implementa lotes entre documentos y un ranking por top 100 en streaming, agrupando ventanas de consulta y fragmentos por similitud máxima. Las pruebas locales con modelo simulado verificaron equivalencia de rankings y desempate, y `scripts/embedding_full_domain_1a.py` pasó una prueba integrada sintética, incluyendo consultas largas. Son pruebas de lógica, no una garantía de rendimiento en GPU. El job real genera rankings separados para las consultas largas recortadas y por ventanas y compara frente a BM25 sobre el **corpus completo del dominio**, sin usar gold para seleccionar candidatos. No persiste los embeddings ni permite reanudar parcialmente un índice.

Con extrapolación simple de las muestras limitadas, Economics necesitaría aproximadamente 0,29 h y 0,35 h y History 1,30 h y 1,71 h, respectivamente para 512 y 1024, más carga del modelo, documentos extremos y puntuación de muchas consultas; los tiempos reales pueden ser mayores. Se planearon límites de 1 h para cada variante de Economics y 3 h para cada variante de History (máximo conjunto estimado USD 6,40 en L4). Si una corrida llega al límite puede no guardar rankings completos; revisar sus resultados antes de sacar conclusiones.

Las cuatro corridas terminaron con estado **COMPLETED** y código 0. Sus resultados fueron descargados y validados el 11 de noviembre de 2026:

| Dominio / corte | Job | Carpeta de salida | Bucket dentro de `CarlosAGDev/jobs-artifacts` |
| --- | --- | --- | --- |
| Economics 512/64 | [6af3d818ab34849891adb6a4](https://huggingface.co/jobs/CarlosAGDev/6af3d818ab34849891adb6a4) | `full-1a-economics-512_64-20261111T025042Z` | `cloud_full_1a-30bae462` |
| Economics 1024/128 | [6af3d942ab34849891adb7ed](https://huggingface.co/jobs/CarlosAGDev/6af3d942ab34849891adb7ed) | `full-1a-economics-1024_128-20261111T025549Z` | `cloud_full_1a-0572480e` |
| History 512/64 | [6af3d95fab34849891adb7fe](https://huggingface.co/jobs/CarlosAGDev/6af3d95fab34849891adb7fe) | `full-1a-history-512_64-20261111T025606Z` | `cloud_full_1a-31d49f96` |
| History 1024/128 | [6af3d98cab34849891adb81c](https://huggingface.co/jobs/CarlosAGDev/6af3d98cab34849891adb81c) | `full-1a-history-1024_128-20261111T025635Z` | `cloud_full_1a-a46124ef` |

`scripts/sync_full_1a.ps1` sincroniza los cuatro buckets a `runs/cloud_full_1a/` leyendo el token de `.env` sin imprimirlo. Una vez finalizados, `scripts/analyze_full_1a.py --runs <las cuatro carpetas>` verifica cobertura, IDs, formatos y métricas y escribe `runs/analysis/full_1a/`. Ninguno de estos jobs hace checkpoints intermedios para reanudar; si falla o alcanza el límite habrá que revisar las salidas disponibles. Scripts adicionales: `scripts/hf_full_domain_1a.ps1`, `scripts/task_1a_batched.py`, `scripts/benchmark_1a_batching.py`, `scripts/embedding_full_domain_1a.py`, `scripts/cloud_full_domain_1a.sh`. Los resultados del benchmark están en `runs/cloud_benchmark_1a/batch-bench-1a-20261111T024649Z/benchmark.json`.

### Resultados completos de Economics e History

| Dominio / dev | Consultas | BM25 nDCG@10 | Embedding 512/64 | Embedding 1024/128 |
| --- | ---: | ---: | ---: | ---: |
| Economics | 25 | 0,0467 | 0,2591 | 0,2487 |
| History | 240 | 0,0873 | 0,3137 | 0,3048 |

Para las consultas que exceden 2048 tokens, los números de la tabla usan el recorte inicial. El informe completo incluye también la variante de ventanas. En estos dos dominios hay **siete** consultas largas (una de Economics/train y seis de History): algunas mejoran con ventanas y otras empeoran; dos consultas de History/train dan cero en ambos métodos para las dos configuraciones. Una consulta adicional larga de HSM queda fuera de estos jobs. En IOTA/dev, anteriormente 1024 obtuvo 0,7660 frente a 0,6554 con 512, pero había solo tres consultas. La diferencia entre tamaños debe seguirse evaluando por dominio; los resultados de los dos dominios no son el promedio oficial de 13.

Se verificó que cada corrida cubriera su corpus completo (74.692 documentos Economics y 200.252 History), que cada consulta tuviera 100 IDs únicos y que nDCG@10 y Recall@10 se recalcularan desde los TREC con `pytrec_eval`. El [informe local](../../runs/analysis/full_1a/report.md) y `summary.json` contienen valores por split y por consulta larga. Son resultados de búsqueda densa sola: falta evaluar fusión con BM25 y reordenamiento temporal. Los embeddings no se conservaron como índice.

Tiempo de ejecución GPU: Economics 512 20m19s, Economics 1024 25m58s, History 512 1h41m44s, History 1024 2h09m09s. Total aproximado 4h37m10s; a USD 0,80/h en L4 el cómputo equivale a unos USD 3,70, sujeto a redondeo y facturación de la cuenta. La inferencia con 1024 tardó más pese a generar menos fragmentos. La comparación se hizo en la configuración optimizada de lote 8, no demuestra cuál tamaño será mejor o más eficiente en todos los dominios.

## Experimento E02: fusión BM25 + EmbeddingGemma

El 11 de noviembre de 2026 se ejecutó localmente en Docker `scripts/experiment_1a_rrf.py` sobre los rankings guardados de IOTA, Economics e History, en train y dev. Usó RRF con `k=60`, pesos iguales y los 100 primeros resultados de cada recuperador, sin ajustar parámetros en train ni dev. Las variantes head y ventanas de consulta se evaluaron por separado en Economics e History. No se ejecutó GPU ni se generaron embeddings nuevos.

| Dominio / dev | Consultas | Corte | BM25 nDCG@10 | Embedding nDCG@10 | RRF nDCG@10 |
| --- | ---: | --- | ---: | ---: | ---: |
| IOTA | 3 | 512/64 | 0,3309 | 0,6554 | 0,6438 |
| IOTA | 3 | 1024/128 | 0,3309 | 0,7660 | 0,6692 |
| Economics | 25 | 512/64 | 0,0467 | 0,2591 | 0,1139 |
| Economics | 25 | 1024/128 | 0,0467 | 0,2487 | 0,1188 |
| History | 240 | 512/64 | 0,0873 | 0,3137 | 0,1489 |
| History | 240 | 1024/128 | 0,0873 | 0,3048 | 0,1495 |

La tabla usa head; en Economics/dev no hay consultas largas y en History/dev dos consultas pueden diferir con ventanas. La fusión fija mejora sobre BM25 pero baja frente a EmbeddingGemma en estos tres dominios. En History/dev, con 512/64, 18 consultas mejoran y 157 empeoran frente a denso; 65 empatan. Es razonable investigar si el peso idéntico del ranking BM25 introduce demasiados candidatos poco útiles, pero el resultado por sí solo no prueba la causa. En dev, los top 100 de BM25 no incluyen puntuaciones cero y se solapan con los top 100 densos en promedio 22 documentos para IOTA, 17,52 para Economics y 18,68 para History (corte 512). Los resultados cubren tres de trece dominios y no son el promedio oficial.

El [informe](../../runs/experiments/task_1a/runs/rrf60-20261112T032407928294Z/report.md), `summary.json` y los rankings TREC están en `runs/experiments/task_1a/runs/rrf60-20261112T032407928294Z/`. El script verifica IDs, ranks y qrels, y guarda SHA-256 de los rankings de entrada. Se recalculó nDCG@10 desde los seis archivos TREC de dev con `pytrec_eval` y coincidió con el resumen. La fusión considera la unión de dos rankings top 100 y devuelve su top 100; no puede recuperar documentos ausentes de ambos. Como siguiente experimento, evaluar pesos y profundidades usando **train** para seleccionar, luego comparar una sola configuración elegida en dev y conservar EmbeddingGemma puro como referencia. No hay aún filtro ni reranking temporal implementado.

## Experimento E02b: fusión ponderada

El 11 de noviembre de 2026 `scripts/experiment_1a_weighted_rrf.py` probó pesos BM25 de 0, 0,05, 0,10, 0,20, 0,35, 0,50 y 1 sobre los rankings existentes, con k=60 y top 100 de cada sistema. Se eligió **un solo peso por tamaño de fragmento** usando la media de nDCG@10 entre IOTA, Economics e History en train, con igual peso a cada dominio. En caso de empate se favorece el menor peso BM25. Solo se evaluó en dev el peso elegido y las referencias. Ambas configuraciones seleccionaron **5 % BM25 y 95 % EmbeddingGemma**; media macro train 0,2596 (512) y 0,2623 (1024), frente a 0,2511 y 0,2571 con solo denso.

| Dominio/dev | Corte | Gemma nDCG@10 | Fusión seleccionada nDCG@10 |
| --- | --- | ---: | ---: |
| IOTA (3 consultas) | 512 | 0,6554 | 0,6554 |
| IOTA | 1024 | 0,7660 | 0,7660 |
| Economics (25 consultas) | 512 | 0,2591 | 0,2704 |
| Economics | 1024 | 0,2487 | 0,2495 |
| History (240 consultas) | 512 | 0,3137 | 0,2990 |
| History | 1024 | 0,3048 | 0,2880 |

La fusión mejora ligeramente Economics y empeora History; IOTA empata. No hay justificación para sustituir de forma general el sistema denso con esa combinación basándonos en estos dominios. IOTA aporta solo 7 consultas de train a la selección macro, y dev ya se examinó previamente; no tratar estas cifras como prueba independiente definitiva. Las consultas largas usan `head`, sin comparar ventanas en este experimento. Las profundidades y k no se ajustaron. [Informe completo](../../runs/experiments/task_1a/runs/weighted-rrf60-20261112T033852752610Z/report.md), resumen con hashes, métricas por consulta y rankings en la misma carpeta. Se recalcularon las seis métricas dev desde sus archivos TREC con `pytrec_eval` y se verificaron los tres casos elementales de pesos (0, intermedio, 1). No se usó GPU.

## Prueba inicial de EmbeddingGemma 2

El equipo autorizó comparar `google/embeddinggemma-2` con el EmbeddingGemma 300M ya probado. El [job de funcionamiento y costos](https://huggingface.co/jobs/CarlosAGDev/6af536619737d9a9e093b38f), ID `CarlosAGDev/6af536619737d9a9e093b38f`, terminó el 11 de noviembre de 2026 hora de Colombia con estado **COMPLETED**, código 0 y 81 segundos de ejecución. La revisión del modelo está fijada a `f9972ac22e696a105c482202646979e33e4b5a1e`; el tokenizador fue verificado localmente como rápido y compatible con offsets. Según su [ficha](https://huggingface.co/google/embeddinggemma-2), soporta hasta 8192 tokens, vectores de 768 dimensiones y configuración de solo texto. El job usó `sentence-transformers==6.3.0`, `transformers==5.22.2`, L4, bfloat16 y los prompts oficiales `SearchQuery` y `Document`.

Es una prueba pequeña, no una evaluación de ranking: muestra aleatoria reproducible de 128 documentos por dominio (IOTA, Economics, History), fragmentos 512/64 con un máximo de 24 por documento, una muestra larga de History y las ocho consultas largas del informe anterior. Mide velocidad, tokens, VRAM y vectores normalizados y finitos; indica si alguna consulta excede los 8192 tokens. No guarda embeddings ni compara nDCG contra el modelo anterior. Límite de 30 min L4 (máximo aproximado USD 0,40 de cómputo). Los scripts son `scripts/smoke_embeddinggemma2.py`, `scripts/cloud_smoke_embeddinggemma2.sh`, `scripts/hf_smoke_embeddinggemma2.ps1`.

El conteo local con el tokenizador fijado de Gemma 2 indica que las ocho consultas largas tienen entre 2248 y 3534 tokens, incluyendo prefijo y tokens especiales; por longitud caben en el límite anunciado de 8192. Esto no sustituye la prueba de inferencia en GPU ni verifica por sí mismo la ausencia de truncamiento en el pipeline completo.

```powershell
.\scripts\hf_job.ps1 -Action inspect -JobId CarlosAGDev/6af536619737d9a9e093b38f
.\scripts\hf_job.ps1 -Action logs -JobId CarlosAGDev/6af536619737d9a9e093b38f
```

Bucket de salida `hf://buckets/CarlosAGDev/jobs-artifacts/cloud_gemma2_smoke-893c048a`, sincronizado a `runs/cloud_gemma2_smoke/gemma2-smoke-1a-20261112T034529Z/`; se verificaron `exit_code.txt`, `summary.json` y conteos. Generó vectores finitos y normalizados para 384 documentos muestrales (161, 173 y 289 fragmentos para IOTA, Economics e History), a 109,2 / 117,4 / 99,2 fragmentos por segundo respectivamente, con aproximadamente 1 GiB de VRAM según memoria máxima asignada por PyTorch. History limitó 3 documentos a 24 fragmentos. Las ocho consultas largas (2248–3534 tokens) produjeron vectores; una muestra de un documento largo de History con 4104 tokens también funcionó. Esos valores no estiman directamente la duración del corpus completo ni miden calidad de ranking. Siguiente paso: estimar precio y tiempo para la comparación completa con iguales datos y métricas antes de lanzarla.

### Comparación completa Gemma 2 contra Gemma 300M

Los tres jobs en L4 con cortes 512/64 y lote 8 terminaron con estado `COMPLETED` y código 0. Los resultados se descargaron y validaron el 12 de noviembre de 2026. Cada corrida cubrió su corpus completo y evaluó recorte de 1900 tokens y texto completo (hasta 8192). Los tiempos de ejecución fueron 5 min 11 s en IOTA, 26 min 56 s en Economics y 2 h 5 min 28 s en History.

| Dominio | Job | Carpeta de salida | Bucket en `CarlosAGDev/jobs-artifacts` |
| --- | --- | --- | --- |
| IOTA | [6af538b8ab34849891aecae4](https://huggingface.co/jobs/CarlosAGDev/6af538b8ab34849891aecae4) | `gemma2-1a-iota-20261112T035527Z` | `cloud_gemma2_full_1a-c6f0a987` |
| Economics | [6af538c5ab34849891aecaea](https://huggingface.co/jobs/CarlosAGDev/6af538c5ab34849891aecaea) | `gemma2-1a-economics-20261112T035542Z` | `cloud_gemma2_full_1a-ba080d9d` |
| History | [6af538d19737d9a9e093b4ec](https://huggingface.co/jobs/CarlosAGDev/6af538d19737d9a9e093b4ec) | `gemma2-1a-history-20261112T035555Z` | `cloud_gemma2_full_1a-53b9554d` |

`scripts/sync_gemma2_full_1a.ps1` sincroniza a `runs/cloud_gemma2_full_1a/`. El [informe comparativo](../../runs/analysis/gemma2_full_1a/report.md) se generó con `scripts/analyze_gemma2_full_1a.py` tras verificar la cobertura de los corpus y las consultas, la unicidad de IDs por ranking y el recálculo de nDCG@10 y Recall@10 desde los TREC. Cada modelo usa su propio tokenizador para los cortes de 512 tokens y el recorte de consultas largas. La comparación mide las configuraciones completas. Los jobs guardaron rankings y métricas.

| Dominio en dev | Consultas | BM25 | Gemma 300M | Gemma 2 recorte | Gemma 2 completa |
| --- | ---: | ---: | ---: | ---: | ---: |
| IOTA | 3 | 0,3309 | 0,6554 | 0,6148 | 0,6148 |
| Economics | 25 | 0,0467 | 0,2591 | 0,1619 | 0,1619 |
| History | 240 | 0,0873 | 0,3137 | 0,3257 | 0,3252 |

Gemma 2 superó a Gemma 300M en History/dev. Gemma 300M obtuvo mejores cifras en IOTA y Economics/dev y en train de los tres dominios. De las siete consultas largas incluidas, usar el texto completo con Gemma 2 mejoró una, empeoró dos y empató cuatro. El caso de HSM se incluyó en la prueba de inferencia, fuera de esta evaluación de rankings.

## E03: reordenamiento por años explícitos

El 12 de noviembre de 2026 se reutilizó el top 100 de EmbeddingGemma 300M (512/64, consultas largas recortadas) en Economics e History. `scripts/experiment_1a_temporal.py` extrae años de cuatro cifras entre 1000 y 2099 de la primera línea de la consulta hasta el primer signo `?`. Para dar un impulso a un candidato exige una mención del mismo año con al menos dos términos de la consulta cerca. La heurística omite marcas de publicación reconocidas y menciones BCE reconocidas. El impulso se suma al coseno en proporción a los años pedidos que coinciden. Los qrels se usaron para evaluar los rankings. La cobertura de años que reporta el script es un indicador léxico, sin validación de que el año corresponda al evento pedido.

| Dominio en train | Consultas | Recall@100 | Sin ningún gold en top 100 | Con gold en top 100 y ninguno en top 10 | Años explícitos |
| --- | ---: | ---: | ---: | ---: | ---: |
| Economics | 58 | 0,7004 | 7 | 17 | 8 |
| History | 561 | 0,7474 | 42 | 120 | 62 |

Se compararon impulsos 0, 0,005, 0,01, 0,02, 0,04 y 0,08 usando nDCG@10 macro de los dos dominios en train. Ganó **0** (0,2515), frente a 0,2502 del mejor impulso positivo (0,02). La configuración elegida conservó las métricas de dev de Gemma, 0,2591 en Economics y 0,3137 en History. De las consultas con al menos dos años explícitos en dev, la señal léxica cubrió todos los años en 1 de 2 consultas de Economics y 1 de 5 de History. Las fechas relativas, siglos y relaciones entre eventos y fechas quedan fuera del alcance de esta regla.

El [resumen de E03](../../runs/experiments/task_1a/runs/temporal-years-20261112T181106063655Z/summary.json) guarda los resultados por consulta, la cuadrícula de train y los diagnósticos. La misma carpeta contiene los TREC seleccionados. El siguiente análisis puede usar las 137 consultas de train con gold entre las posiciones 11–100 y ninguno en el top 10 para comprobar qué evidencia temporal debe reconocer un reordenador.

## E03b: análisis de patrones consulta–documento

El 12 de noviembre de 2026 se ejecutó `scripts/analyze_1a_temporal_patterns.py` en Docker local, sobre las 619 consultas train de Economics e History. Analizó todos sus gold y candidatos top 10, usando los rankings top 100 guardados. Dev no se leyó. El [informe de patrones](TEMPORAL_PATTERN_ANALYSIS.md) incluye ejemplos, límites y propuesta E04; resultados reproducibles con hashes en `runs/analysis/temporal_patterns_1a/`.

Hallazgos: 211 consultas tienen años 1000–2099 únicamente en el cuerpo, omitidos por el extractor inicial de E03; algunas fechas son ejemplos, referencias bibliográficas o contexto, no restricciones. En los 53 fallos de top 10 con años en History, la cobertura de años fue mayor en candidatos no marcados que en gold en 41 consultas. La copia extensa de la pregunta apareció solo en 5/561 consultas de History bajo el criterio de cobertura de al menos 50 % de secuencias únicas de ocho palabras; no explica el problema general. Se documentaron posibles limitaciones de las etiquetas para revisión sin modificar qrels.

Propuesta pendiente: extraer el evento y el rol de cada fecha desde la consulta completa, reordenar por evidencia y relación temporal, y medir por separado el aporte semántico y temporal. Guidance y gold se mantienen exclusivamente para diagnóstico/evaluación. No se lanzó un job ni se acreditó una mejora de ranking con este análisis.

## Orden propuesto de implementación y evaluación

1. Revisar el job y sus resultados. Elegir ventana y solapamiento mediante un análisis del número de fragmentos, longitudes extremas y costo. Mantener política explícita para casos extraordinarios sin descartar documentos silenciosamente.
2. Preparar un entorno reproducible CPU/GPU y hacer una prueba mínima de EmbeddingGemma: consulta y documentos, dimensiones, valores finitos y similitud. Usar los prefijos adecuados una sola vez.
3. Implementar **E01** sobre `iota/train`: leer consultas y corpus del mismo dominio, fragmentar, codificar, guardar índice con metadatos y recuperar. Agregar fragmentos por ID original y generar TREC. Registrar modelo, revisión, dependencia, política de fragmentos, hardware y tiempo.
4. Comparar E01 contra **E00 BM25** en el mismo dominio y split con `pytrec_eval`: nDCG@10, Recall@10 y recall de candidatos. Validar formato e IDs; revisar ejemplos de errores y costos. IOTA es solo prueba de funcionamiento, no promedio de 13 dominios.
5. Implementar **E02** (BM25 + EmbeddingGemma) y comparar frente a ambos por separado. Añadir **E03** (reordenamiento y señales temporales) solo después de estudiar errores; comparar cada cambio con controles y registrar parámetros.
6. Desarrollar principalmente en train; contrastar en dev con los mismos dominios y qrels. Dev ya se consultó para la línea base, por lo que no es completamente intacto; el test oficial sigue oculto. La métrica principal agrega por consulta, luego por dominio y finalmente por los 13 dominios.

## Reutilización para 1b

Los dos retos usan el corpus TEMPO del dominio: si la política de fragmentación, modelo e índice no cambian, 1b puede reutilizar los embeddings y el índice. En 1b cada consulta incorpora la pregunta y un `step_instruction`, y se produce un ranking por `step_id`. Evaluar 1b por separado; una mejora en 1a no garantiza una mejora en 1b.

## E04: piloto de reranker semántico y señal temporal (train y dev)

El 12 de noviembre de 2026 se ejecutó el piloto descrito en [E04_PILOT.md](E04_PILOT.md) sobre el top 100 guardado de EmbeddingGemma 300M 512/64 en Economics e History. Un analizador de reglas (`scripts/temporal_query_1a.py`) lee la consulta completa, extrae el texto del evento y asigna rol (objetivo, ejemplo, cita, referencia, contexto, desconocido) a cada fecha; sin fecha objetivo la consulta queda «desconocida» y no se aplica señal. El reranker es `BAAI/bge-reranker-v2-m3` (rev. `953dc6f6…`), puntuado en L4: [job de train](https://huggingface.co/jobs/CarlosAGDev/6af62b060f431c4f7b565c9b) (740 s) y [job de dev](https://huggingface.co/jobs/CarlosAGDev/6af631720f431c4f7b566683) (722 s), ambos con código 0. Gold, qrels y guidance no entraron en el job ni en el sistema.

| nDCG@10 macro | Train (619) | Dev (265) |
| --- | ---: | ---: |
| A Gemma solo | 0,2515 | 0,2864 |
| B reranker + Gemma (K=100, w=0,5) | 0,2721 | 0,3151 |
| C B + señal temporal con roles (λ=0 elegido en train) | 0,2721 | 0,3151 |
| N B + años sin roles (control) | 0,2733 | 0,3168 |

B mejora a Gemma (+0,0205 en train, IC 95 % [+0,0021, +0,0396]; +0,0286 en dev, IC [+0,0071, +0,0516]). Con validación cruzada de 5 particiones en train, B da 0,2638 frente a 0,2515. **La señal temporal no aportó**: en train empeora al subir su peso y se eligió cero; dev se evaluó una sola vez con esa configuración. Los fallos se concentran en períodos amplios y documentos de la época que no tratan el evento. Los 49 (train) y 20 (dev) casos sin gold en el top 100 no cambian con un reranker. Resultados: `runs/experiments/task_1a/e04/runs/e04-train-20261112T212248/` y `e04-dev-20261112T214916/` (rankings TREC, `summary.json`, `examples.json`, informes). Limitaciones y pasos siguientes en E04_PILOT.md; solo dos dominios, no el promedio de 13.

**E05 preparado (no lanzado):** extractor con LLM de la necesidad temporal, descrito en [E04_PILOT.md](E04_PILOT.md#e05-preparado-no-lanzado-extractor-con-llm-de-la-necesidad-temporal). Scripts `e04_llm_schema.py`, `e04_llm_prepare_queries.py`, `e04_llm_extract_cloud.py`, `cloud_e04_llm_extract.sh`, `hf_e04_llm_extract.ps1` y `e05_llm_temporal_signals.py`. Pendiente de aprobación de alcance y costo.

**E05 ejecutado (extractor LLM, 12 de noviembre de 2026):** Gemma-4-E4B-it extrajo evento y fechas con rol para 884 consultas (job `6af63d0e0f431c4f7b56757e`, ≈ USD 0,32 con el humo). Con los objetivos del LLM, en train las tres variantes eligen λ=0 (C = B, nDCG@10 0,2721); forzando una señal, 20 consultas ganan y 41 pierden. Dev no se reevaluó porque C = B. La señal temporal basada en coincidencia de fechas no mejora el ranking ni con extracción por LLM; ver [E04_PILOT.md](E04_PILOT.md). Siguientes opciones: mejorar la recuperación de candidatos o juzgar pasajes por pares con LLM.

**Alternativas sin LLM ni reglas fijas (investigación, sin implementar):** ver [ALTERNATIVAS_RERANKING_SIN_LLM.md](ALTERNATIVAS_RERANKING_SIN_LLM.md).

**Revisión de evidencia por evento y período:** se anotaron 60 pasajes de 30 consultas de train. Los pocos contrastes de período también difieren del evento o aspecto solicitado. Ver [resultados y datos para el piloto](E06_EVENT_TIME_REVIEW.md).
