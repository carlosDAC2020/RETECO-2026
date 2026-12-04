# Propuesta para 2b y 2c con un modelo abierto

**Estado:** E4B aprobado por el equipo el 9 de noviembre de 2026. El [job completado](https://huggingface.co/jobs/CarlosAGDev/6af272889737d9a9e08e855d) usó L4 y terminó con 38 respuestas por condición. Un primer intento falló durante el arranque por el nombre del ejecutable Python; se corrigió antes de cargar el modelo. No se ha usado la clave de Gemini.

## Primer experimento

Usar `drones/dev` (38 turnos) para comparar dos condiciones con el mismo modelo y los mismos parámetros:

| Condición | Evidencia dada al generador | Salida |
| --- | --- | --- |
| 2b, pasajes gold | Todos los `gold_doc_ids` del turno | Una respuesta por turno |
| 2c, RAG | Los cinco primeros documentos de `run_2a_hist_dev.trec` del BM25 oficial | El ranking TREC y una respuesta por turno |

Los lotes ya preparados están en `runs/generation_inputs/drones_dev_gold.jsonl` y `runs/generation_inputs/drones_dev_retrieved.jsonl`. Se generan con [`scripts/prepare_generation.py`](../scripts/prepare_generation.py). Cada registro conserva el ID del turno, los IDs y textos de evidencia, el prompt y su SHA-256. **No contiene la respuesta de referencia.** El prompt pide una respuesta directa en inglés, basada únicamente en la evidencia, y que exprese incertidumbre si falta soporte. Los documentos se limitan a 3500 caracteres cada uno; en esta muestra no hubo truncamientos.

## Modelo y hardware para decidir

| Opción | Modelo de instrucciones | Memoria estimada en BF16 | Job propuesto | Tarifa de cómputo |
| --- | --- | ---: | --- | ---: |
| A, inicio económico | [`google/gemma-4-E4B-it`](https://huggingface.co/google/gemma-4-E4B-it) | 17,9 GB | L4, 24 GB VRAM | USD 0,80/h |
| B, mayor capacidad | [`google/gemma-4-12B-it`](https://huggingface.co/google/gemma-4-12B-it) | 26,7 GB | L40S, 48 GB VRAM | USD 1,80/h |

Las cifras de memoria son aproximaciones publicadas por [Google](https://ai.google.dev/gemma/docs/core); las tarifas son las de [Hugging Face Jobs](https://huggingface.co/docs/hub/jobs-pricing) consultadas el 9 de noviembre de 2026. **E4B** significa unos 4,5 mil millones de parámetros efectivos, aunque el checkpoint tiene alrededor de 8 mil millones en total. La opción B puede dar respuestas mejores, pero eso es una hipótesis; no hay una medida de RETECO que compare directamente ambos modelos. Ambos son abiertos, de instrucciones y con licencia Apache 2.0 en sus fichas de Hugging Face.

La primera corrida usa **E4B en L4**, con un job limitado a una hora (límite aproximado de cómputo: USD 0,80). Revisaremos las 76 respuestas de `drones/dev` antes de correr el 12B o el conjunto completo. [vLLM](https://docs.vllm.ai/en/latest/models/supported_models/) declara soporte para ambas arquitecturas. El job carga los pesos una sola vez, procesa los dos lotes y guarda respuestas, IDs de evidencia, configuración, tiempos, versión de modelo y logs en el bucket privado `jobs-artifacts` y en `runs/cloud/` al sincronizar. No se envía `GOOGLE_API_KEY`.

## Evaluación

Para 2c se conservará un ranking suficientemente largo para nDCG@10; **la respuesta se generará solo con sus cinco primeros pasajes**, como exige el [plan oficial](https://datascienceuibk.github.io/RETECO/evaluation.html). Compararemos la recuperación de 2c con nDCG@10 y examinaremos respuestas de 2b y 2c para corrección, cobertura, relevancia, coherencia conversacional y fidelidad a los pasajes. Las puntuaciones oficiales de generación dependen del juez de los organizadores; el análisis local será diagnóstico. El esquema final de envío JSONL aún debe comprobarse cuando lo publiquen.

Para reproducir la primera corrida: `powershell -File scripts/hf_generation_job.ps1 -DryRun` muestra la configuración y el mismo comando sin `-DryRun` la envía. El lanzador lee `HF_TOKEN` de `.env` sin imprimirlo; `scripts/hf_job.ps1 -Action inspect|logs|sync` permite supervisar y bajar las salidas. El modelo está fijado al commit `4ecc2ba63bcac23ba4a767fc87025b1450f84c9c` en [`scripts/cloud_generate.py`](../scripts/cloud_generate.py), con `max_model_len=8192`, máximo 256 tokens de respuesta y muestreo determinista. La salida está en `runs/cloud/gemma4-e4b-drones-20261110T012519Z/`.

El diagnóstico de [`scripts/analyze_generation.py`](../scripts/analyze_generation.py) confirma 38 respuestas para 2b y 38 para 2c, todas terminadas por `stop` y ninguna vacía. En 2c, al menos un documento gold aparece en el top 5 para el **57,9 %** de los turnos; la cobertura media de documentos gold es **29,9 %**. Es una medida de recuperación, no de fidelidad de la respuesta: un documento no marcado como gold también puede contener información útil. La comparación léxica con la respuesta de referencia da F1 de subsecuencia común de 0,2065 (2b) y 0,2050 (2c), **solo diagnóstico**; el juez oficial no está disponible localmente. Los 38 pares de respuestas y sus pasajes están en `runs/analysis/gemma4-e4b-drones-20261110T012519Z/turn_review.csv`.

## Estimación de la extensión a los diez dominios restantes

Preparados localmente el 10 de noviembre de 2026: **820 turnos dev**, dos prompts por turno (**1.640 generaciones**), **2.896.172 tokens de entrada** según el tokenizador del checkpoint fijado, y **23,8 MB** de archivos de entrada. La corrida de Drones usó 120.062 tokens de entrada y 4.204 tokens de salida; tardó **268 segundos** en L4, incluidos unos 3 minutos de descarga y carga del modelo. Escalando la fase de inferencia por volumen de tokens, el cálculo central es de unos **35 minutos**. Para variación de longitudes, lotes y arranque, presupuestar **40–60 minutos**. A [USD 0,80/h en L4](https://huggingface.co/docs/hub/jobs-pricing), serían aproximadamente **USD 0,53–0,80** de cómputo. Un `--timeout 90m` limitaría el cómputo de un job a unos **USD 1,20**; la facturación real se hace por minuto y puede variar con redondeos y estado de arranque.

Dos anomalías de datos/configuración detectadas antes del job: un prompt `psychology/dev` tiene **9.980 tokens**, por encima del límite de 8.192 de la prueba; propongo subir `max_model_len` a **12.288** y verificar memoria en L4. Tres turnos `politics/dev` citan el mismo ID gold ausente de `documents.jsonl`; hay otros pasajes gold disponibles para esos turnos. Los prompts preparados conservan `missing_passage_ids` para que esta limitación quede reportada y no se confunda con una evaluación gold completa.

El lanzador admite `-Scope remaining` y `-MissingGoldPolicy use_available|skip`. Ambos modos pasaron la validación de sintaxis y el `-DryRun` de Hugging Face. El equipo eligió la **opción 1** y el [job de los diez dominios](https://huggingface.co/jobs/CarlosAGDev/6af333559737d9a9e090c61a) **terminó correctamente** el 10 de noviembre de 2026 con L4 y contexto 12.288. Consumió 27 minutos y 7 segundos de GPU, frente al límite de 90 minutos; a la tarifa de USD 0,80/h consultada para L4, el cómputo estimado es unos **USD 0,36**, sujeto al redondeo de facturación. El bucket se sincronizó con `scripts/hf_job.ps1 -Action sync -BucketUri hf://buckets/CarlosAGDev/jobs-artifacts/cloud-c35f90b7`. Opciones consideradas:

1. **Recomendada — usar pasajes gold disponibles:** procesar los 820 turnos en 2b y 2c (1.640 respuestas); marcar los tres casos de Política como evidencia incompleta. Contexto 12.288, L4, límite 90 minutos (máximo aproximado USD 1,20 de cómputo).
2. **Excluir los tres casos incompletos de 2b:** 817 respuestas 2b y 820 de 2c (1.637); el informe deja constancia de los tres turnos sin respuesta 2b. Mismo hardware y límite.
3. **Esperar una corrección de los datos:** no gastar GPU ahora; escribir a los organizadores sobre el ID gold ausente y preparar de nuevo los prompts cuando exista una versión corregida.

El contexto de 12.288 sí se verificó en esta corrida. Los diez dominios restantes produjeron **820 respuestas 2b y 820 respuestas 2c**; con las 38 por condición de Drones, la línea base cubre **858 turnos por subtarea** en los once dominios RECOR/dev. Todas las salidas son no vacías y tienen IDs únicos alineados con los datos. De las 1.716 respuestas, **cuatro** llegaron al límite de 256 tokens y pueden estar cortadas. Los **tres** turnos de Política con el ID gold ausente conservaron los demás pasajes gold y quedaron marcados en los detalles.

El [informe diagnóstico](../runs/analysis/generation_full/report.md) incluye conteos, terminación, hit@5, cobertura de pasajes gold y F1 léxico de subsecuencia por dominio. Los 858 pares de respuestas están en `runs/analysis/generation_full/turn_review.csv`. Este F1 local **no sustituye** las métricas del juez oficial de generación. La recuperación BM25 tiene sus métricas nDCG@10 separadas en el [informe de baselines](../runs/analysis/report.md). La siguiente fase es revisar errores y mejorar el sistema, conservando esta corrida como referencia; la prueba oculta y el juez oficial de generación todavía no están disponibles.
