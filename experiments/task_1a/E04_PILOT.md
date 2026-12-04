# E04 — Piloto: análisis temporal de la consulta + reranker semántico

Fecha: 12 de noviembre de 2026. Estado: train y dev ejecutados y evaluados (dev una sola pasada).

## Qué se probó

Candidatos: top 100 guardado de EmbeddingGemma 300M 512/64 (consultas largas recortadas) en Economics e History. Se compararon cuatro sistemas, todos sobre esos mismos candidatos:

| ID | Sistema | Descripción |
| --- | --- | --- |
| A | Gemma solo | Ranking guardado. |
| R / B | Reranker semántico | `BAAI/bge-reranker-v2-m3` (rev. `953dc6f6…`, fp16). Entrada: texto del evento extraído de la consulta + mejor ventana de 320 palabras del documento. B = `(1-w)·z(reranker) + w·z(Gemma)` sobre los K primeros; R es w=0. |
| C | B + señal temporal con roles | `+λ·cobertura` si el documento es «compatible» con la fecha objetivo, `−λ·μ` si «incompatible», 0 si «desconocido». Los parámetros (K, w) de B se fijan primero, de modo que C − B aísla lo temporal. |
| N | B + años sin roles (control) | Igual que C, pero cuenta cualquier año de la consulta sin distinguir su rol. |

**Analizador de consulta** (`scripts/temporal_query_1a.py`, reglas, solo texto de la consulta): saca el texto del evento (título + frases con «?») y todas las expresiones de fecha (años, rangos, décadas, siglos, BCE, WW1/WW2) con rol `target`, `example`, `quote`, `reference`, `context` o `unknown`, y relación `at`/`before`/`after`. Solo `target` restringe. Sin fecha objetivo la consulta queda **«desconocido»** y el sistema se abstiene. En train: 160 de 619 consultas tienen fecha objetivo.

**Relación consulta–documento**: una fecha del documento cuenta solo si su ventana de ±110 caracteres comparte al menos 2 términos del evento; si no hay ninguna así, la relación es «desconocida» y no se penaliza. Es una heurística léxica, no una verificación del evento.

**Separación de entradas**: el sistema solo recibe consulta y documento. `gold_ids`, `gold_answers`, qrels y `guidance` se leen únicamente en `e04_evaluate.py` y `e04_temporal_diagnostic.py` para medir y describir. El job de GPU no los recibe.

## Reproducir

```powershell
# 1. Entradas y señales temporales (CPU, local; ~6 min en train)
docker compose run --rm -T dev python scripts/e04_prepare_inputs.py --split train
# 2. Puntuación del reranker en GPU (L4, ~12 min, ~USD 0,16); sincronizar luego el bucket que imprime el lanzamiento
.\scripts\hf_e04_rerank.ps1 -Split train
# 3. Evaluación, selección de parámetros y validación cruzada (CPU)
docker compose run --rm -T -e PYTHONPATH=/workspace/scripts dev python scripts/e04_evaluate.py --split train --scores runs/cloud_e04/<label>/scores.jsonl
# 4. Diagnóstico de la señal temporal forzada (λ=0,5), solo train
docker compose run --rm -T -e PYTHONPATH=/workspace/scripts dev python scripts/e04_temporal_diagnostic.py --scores runs/cloud_e04/<label>/scores.jsonl --summary runs/experiments/task_1a/e04/runs/<train-run>/summary.json --out <ruta>.json
# 5. Dev, una sola vez, con la configuración congelada de train
docker compose run --rm -T dev python scripts/e04_prepare_inputs.py --split dev
.\scripts\hf_e04_rerank.ps1 -Split dev -Timeout 30m
docker compose run --rm -T -e PYTHONPATH=/workspace/scripts dev python scripts/e04_evaluate.py --split dev --scores runs/cloud_e04/<label-dev>/scores.jsonl --frozen runs/experiments/task_1a/e04/runs/<train-run>/summary.json
```

`e04_evaluate.py --split dev` crea `runs/experiments/task_1a/e04/dev_evaluated.lock` y se niega a repetir sin `--allow-rerun`. En PowerShell 5.1 los avisos de Docker por stderr pueden mostrarse como error aunque el comando haya funcionado; comprobar el código de salida y el estado del job. El `.env` con `HF_TOKEN` no se imprime.

Salidas: `runs/experiments/task_1a/e04/inputs_<split>/` (entradas, `manifest.json` con SHA-256), `runs/cloud_e04/<label>/` (puntuaciones y manifiesto del job), `runs/experiments/task_1a/e04/runs/e04-<split>-<fecha>/` (`summary.json`, `report.md`, `examples.json`, rankings TREC de A, R, B, C y N).

Corrida de referencia: train, job `CarlosAGDev/6af62b060f431c4f7b565c9b` (`e04-rerank-train-20261112T210841Z`, 633,7 s de inferencia, 740 s en total), evaluación `e04-train-20261112T212248`.

## Resultados en train (619 consultas)

| Sistema | nDCG@10 macro | Recall@10 macro | Economics | History | nDCG@10 fuera de muestra* |
| --- | ---: | ---: | ---: | ---: | ---: |
| A Gemma solo | 0,2515 | 0,3460 | 0,2039 | 0,2992 | 0,2515 |
| R reranker solo | 0,2364 | 0,3071 | 0,1768 | 0,2960 | 0,2364 |
| **B** reranker + Gemma (K=100, w=0,5) | **0,2721** | 0,3646 | 0,2201 | 0,3240 | 0,2638 |
| **C** B + señal temporal con roles (λ=0) | 0,2721 | 0,3646 | 0,2201 | 0,3240 | 0,2633 |
| N B + años sin roles (λ=0,25) | 0,2733 | 0,3672 | 0,2222 | 0,3244 | 0,2620 |

\* Selección repetida en 4/5 de train y medida en el 1/5 restante (5 particiones, semilla 42).

- **B − A = +0,0205** (bootstrap pareado 95 % [+0,0021, +0,0396]); B gana en 237 consultas, pierde en 148 y empata en 234. La mejora viene de las 137 consultas con gold en 11–100: nDCG@10 de 0 a 0,065. En las 433 con gold en el top 10 sube de 0,4150 a 0,4287. Las 49 sin gold en el top 100 siguen en 0.
- **La señal temporal no mejora en train.** nDCG@10 de C sobre la cuadrícula λ∈{0, 0,25, 0,5, 1, 2}, μ∈{0, 0,5, 1} baja de 0,2721 (λ=0) a 0,2539 (λ=2, μ=1). Se eligió λ=0, de modo que C = B. El control con años sin roles queda dentro del ruido (N − B = +0,0012, IC [−0,0013, +0,0043]); no hay evidencia de que distinguir roles ayude.
- **Diagnóstico forzando λ=0,5 en las 160 consultas con fecha objetivo:** cambia 61 (17 ganan, 44 pierden); de 159 documentos que entran al top 10, 6 son gold. Archivo: `runs/experiments/task_1a/e04/runs/e04-train-20261112T212248/temporal_diagnostic_lam0.5.json`.

### Aciertos y fallos de la señal temporal (λ=0,5, train)

| Caso | Consulta | Resultado |
| --- | --- | --- |
| Acierto | History `68708_391`, «Did Joseph Goebbels really say this about German opposition in 1933?» (objetivo 1933, título) | Un gold pasa del puesto 12 al 6: menciona «March 13, 1933 … Goebbels» junto al evento. |
| Acierto | Economics `50799_200`, inflación antes del shock de Nixon, agosto de 1971 | Un gold sube del 11 al 7 con «August 15, 1971 … Nixon … New Economic Policy». |
| Fallo | History `69161_366`, soviéticos y submarinos italianos «after WW2» | Entra un documento «compatible» que dice «Imagine that WWII was never fought»; los dos gold bajan del 1–2 al 2–3. |
| Fallo | History `58525_675`, malaria en fuerzas de EE. UU. durante la Segunda Guerra Mundial | Entran documentos genéricos sobre la guerra; «World War II» es compatible con casi todo. Los gold caen a los puestos 15–19. |
| Fallo | History `71167_234`, ¿Mozart oído por una persona común en el siglo XVIII? | «18th century» es compatible con casi todo el corpus; entran documentos sobre Cook. |

Patrón: fechas puntuales de título ligadas al evento ayudan; períodos amplios («siglo XVIII», «WW2») hacen «compatible» a casi cualquier documento de la época. Un documento puede ser compatible por fecha y no hablar del evento.

Otros fallos del pipeline completo (B frente a A): History `71112_238` (consulta que es una cita, bajó −0,54) y Economics `58404_168` (impuesto al valor del suelo, −0,37) muestran que el reranker también puede degradar casos donde Gemma ya acertaba.

## Limitaciones

- El analizador es de reglas, no un modelo de lenguaje. «Evento» = título más frases con «?». Reconocer qué evento exacto se pregunta y su intervalo con razonamiento semántico requeriría un extractor LLM (otro job y costo, no incluido).
- Los parámetros de train se eligieron sobre las mismas 619 consultas; la validación cruzada es la estimación fuera de muestra. Solo dos dominios, no el promedio de 13.
- Los candidatos no marcados no son negativos verdaderos; los qrels pueden ser incompletos o inconsistentes (ver `TEMPORAL_PATTERN_ANALYSIS.md`).
- Un reranker solo reordena el top 100: no cambia Recall@100 ni resuelve las 49 consultas sin gold en el top 100. Eso exige mejorar la recuperación de candidatos.
- Dev ya fue consultado en experimentos previos; no es completamente intacto.

## Resultados en dev (una sola pasada, configuración congelada de train)

Job [`6af631720f431c4f7b566683`](https://huggingface.co/jobs/CarlosAGDev/6af631720f431c4f7b566683) (`e04-rerank-dev-20261112T213632Z`, 26.500 pares, 270,7 s de inferencia, 722 s en total, código 0). Evaluación `runs/experiments/task_1a/e04/runs/e04-dev-20261112T214916/`; el bloqueo `dev_evaluated.lock` impide repetirla sin `--allow-rerun`. Se recalcularon los cinco sistemas desde los TREC con `pytrec_eval` y coincidieron. Parámetros congelados: B = (K=100, w=0,5); C = (λ=0, μ=0); N = λ 0,25.

| Sistema | nDCG@10 macro | Recall@10 macro | Economics (25) | History (240) |
| --- | ---: | ---: | ---: | ---: |
| A Gemma solo | 0,2864 | 0,3669 | 0,2591 | 0,3137 |
| R reranker solo | 0,2857 | 0,3349 | 0,2476 | 0,3239 |
| **B** reranker + Gemma | **0,3151** | 0,3908 | 0,2778 | 0,3523 |
| C B + señal temporal con roles (λ=0) | 0,3151 | 0,3908 | 0,2778 | 0,3523 |
| N B + años sin roles | 0,3168 | 0,3941 | 0,2823 | 0,3512 |

- **B − A = +0,0286** (IC bootstrap 95 % [+0,0071, +0,0516]); 114 consultas ganan, 60 pierden y 91 empatan. Mejora en ambos dominios. Con gold en 11–100 (47 consultas) pasa de 0 a 0,061; con gold en el top 10 (198) de 0,4129 a 0,4477; las 20 sin gold en el top 100 siguen en 0.
- **C = B por construcción**, porque train eligió λ=0; N − B = +0,0017 (IC [−0,0011, +0,0062]). Ningún resultado de dev indica aporte de la señal temporal con roles ni de la de años sin roles.
- Los candidatos «compatibles» de las 64 consultas dev con fecha objetivo son gold el 4,1 % de las veces, frente al 2,6 % de los «desconocidos» y el 1,9 % de los «incompatibles»: misma dirección que en train, pero el reranker ya absorbe esa información.

## Conclusión del piloto

1. **Lo que sí funcionó: un reranker semántico con Gemma.** Reordenar el top 100 de Gemma con `bge-reranker-v2-m3` interpolado 50/50 con Gemma sube nDCG@10 +0,0205 en train y +0,0286 en dev. El reranker solo no supera a Gemma; la combinación sí.
2. **Lo que no se demostró: aporte específico del análisis temporal.** Con este analizador de reglas y esta forma de combinar, añadir la relación temporal no mejora ni en train ni en dev. Los fallos observados vienen de períodos amplios («WW2», «siglo XVIII») y de documentos de la época que no tratan el evento, no de un error de extracción de fechas.
3. **Pendiente razonable:** (a) extractor del evento con LLM y relación temporal verificada contra el evento, no solo la ventana léxica; (b) restringir la señal a fechas puntuales o intervalos estrechos; (c) mejorar la recuperación de candidatos para los 49 + 20 casos sin gold en el top 100.

Costo en L4 de esta etapa: unos 12 + 12 min de job (train + dev), del orden de USD 0,3 en total a la tarifa de USD 0,80/h, sujeto a facturación.

## E05 (preparado, **no lanzado**): extractor con LLM de la necesidad temporal

Motivo: en E04 los fallos de la señal temporal vienen de reglas léxicas (períodos amplios, fechas sin relación con el evento). E05 sustituye solo la extracción de la consulta por un LLM y mantiene el resto (candidatos, pasajes y puntuaciones del reranker de E04), así que C − B vuelve a aislar la contribución temporal.

- **Modelo y motor:** `google/gemma-4-E4B-it` rev. `4ecc2ba6…`, `vllm/vllm-openai:gemma4` (vLLM 0.19.1.dev6), L4, determinista (T=0, sin «thinking»), mismos que los jobs de generación ya validados.
- **Entrada:** solo el texto de la consulta renderizado (título + cuerpo, citas marcadas con `>`, sin URL). 884 consultas (619 train + 265 dev); prompt medio 1.250 tokens (máx. 2.766), de los cuales ~950 son instrucciones y tres ejemplos inventados que vLLM cachea. Solo 3 consultas superan 6.000 caracteres y se truncan. Sin gold, qrels ni guidance.
- **Salida (JSON con esquema):** `target_event`, `entities`, `question_type`, `no_date_needed` y `time_expressions[]` con texto literal, rol (`target/example/context/reference/quote/unknown`), años inicio/fin, relación y confianza. Validación local: texto de cada fecha debe aparecer literalmente en la consulta, años enteros en [−3000, 2100], intervalos coherentes; lo no confiable pasa a `unknown` y una salida inválida hace que la consulta se abstenga.
- **Variantes de señal (se eligen en train, nunca en dev):** `all`, `narrow10` (descarta períodos de más de 10 años) y `narrow10_med` (además, confianza media o alta).

```powershell
# 1. Entradas (CPU, local)
docker compose run --rm -T dev bash -c "PYTHONPATH=/workspace/scripts:/opt/venv/lib/python3.12/site-packages /data/experiments/task_1a/venv/bin/python scripts/e04_llm_prepare_queries.py"
# 2. Humo: 24 consultas de train; comprueba esquema de vLLM, validez del JSON y velocidad
.\scripts\hf_e04_llm_extract.ps1 -Scope smoke -Timeout 30m
# 3. Completo: train + dev (consulta solamente; dev se evalúa luego una sola vez)
.\scripts\hf_e04_llm_extract.ps1 -Scope all -Timeout 1h
# 4. Señales temporales con la extracción del LLM (CPU, ~7 min por split) y evaluación con las puntuaciones de E04
docker compose run --rm -T -e PYTHONPATH=/workspace/scripts dev python scripts/e05_llm_temporal_signals.py --split train --extractions runs/cloud_e04_llm/<label>/extractions.jsonl
docker compose run --rm -T -e PYTHONPATH=/workspace/scripts dev python scripts/e04_evaluate.py --split train --scores runs/cloud_e04/e04-rerank-train-20261112T210841Z/scores.jsonl --inputs runs/experiments/task_1a/e04/inputs_train_llm_<variante> --out runs/experiments/task_1a/e04
```

Probado en local sin GPU: validador y conversor con salidas buenas y malas, render real de consultas, conteo de tokens con el tokenizador fijado, `--dry-run` del job y la integración de señales con extracciones sintéticas. **No probado:** la API `structured_outputs` de vLLM 0.19.1 en la imagen real (hay respaldo a generación libre con validación estricta) ni la calidad del modelo; por eso el paso 2 va primero.

### E05 paso 1 (humo): resultado

Job [`6af6385e5f2f1b7284b8d7d9`](https://huggingface.co/jobs/CarlosAGDev/6af6385e5f2f1b7284b8d7d9) (`e05-llm-smoke-20261112T220613Z`): **COMPLETED**, código 0, 383 s en total (≈ USD 0,085 en L4), 36 s de generación para 24 consultas de train (muestra determinista por hash), ~5,8 min de arranque. Salida en `runs/cloud_e04_llm/e05-llm-smoke-20261112T220613Z/`.

- **Técnico:** `structured_outputs` de vLLM 0.19.1 funcionó (`structured_outputs: true`); 24/24 JSON válidos, 0 salidas cortadas, 0 incidencias de validación (ninguna fecha fuera del texto). Salida media 112 tokens (máx. 228), prompt medio 1.237. Ritmo ≈ 0,67 consultas/s con lote 16.
- **Cobertura frente a las reglas:** consultas con al menos un objetivo con años utilizables, 11 de 24 (LLM) frente a 7 de 24 (reglas). El LLM recupera casos que las reglas pierden, p. ej. «First Jewish–Roman War (66–73 CE)» (66–73) o «before 1880»; ya no marca como objetivo años que aparecen como ejemplos (p. ej. 1934 y 1959 en `65653_514`, que las reglas tomaban como objetivo).
- **Errores observados (revisión manual de las 24, sin gold):** `57102_701` marca 1789 como objetivo con confianza alta (es contexto); `63859_554` marca «07 MAY 1763» como objetivo (probable fecha de un texto citado); `66200_491` da relación «after» a 1434 y un objetivo relativo sin años («almost two millennia before»), que queda inutilizable. También hay objetivos amplios («17th and 18th century», 1601–1800) que la variante `narrow10` descarta. Hay casos donde el LLM no puede resolver un período sin fechas (`Battle of Stalingrad` sin años): quedan sin restricción.
- **Lectura:** 3 de 24 consultas con un rol dudoso y 1 con relación dudosa; no mide precisión en el conjunto. La calidad final se juzga por el efecto en nDCG de train, no por esta muestra.

### E05 paso 2 (completo): extracción y resultados en train

Job [`6af63d0e0f431c4f7b56757e`](https://huggingface.co/jobs/CarlosAGDev/6af63d0e0f431c4f7b56757e) (`e05-llm-all-20261112T222613Z`): **COMPLETED**, código 0, 1.042 s en total (≈ USD 0,23 en L4), 697,7 s de generación para 884 consultas (619 train + 265 dev). Salida: `runs/cloud_e04_llm/e05-llm-all-20261112T222613Z/`. Con el humo (USD 0,085), E05 costó unos USD 0,32.

- **Validez:** 864 JSON válidos y 20 inválidos (10 en train, 10 en dev), todos cortados por el límite de 320 tokens: consultas con 7–8 fechas, casi todas de referencia. Esas consultas se abstienen. Dos fechas fuera del texto de la consulta y 44 años fuera de rango o un intervalo invertido quedaron neutralizados por el validador.
- **Cobertura:** objetivos con años utilizables en 192/619 consultas de train y 77/265 de dev (reglas de E04: 160/619 y 64/265). Con `narrow10` quedan 149 en train.
- **Resultado en train (mismas puntuaciones de reranker de E04):** las tres variantes (`all`, `narrow10`, `narrow10_med`) eligen **λ=0**, así que **C = B = 0,2721** de nDCG@10 macro. Con λ>0 empeora o queda igual (`narrow10`: λ=0,5 → 0,2718; λ=2 → 0,2611). Validación cruzada de 5 particiones: B 0,2638; C 0,2631–0,2634; N (años sin roles) 0,2620. Los candidatos «compatibles» son gold 4,2–4,3 % frente a 2,4–2,5 % de los «desconocidos», igual que con reglas.
- **Diagnóstico forzando λ=0,5 con `narrow10`** (149 consultas con objetivo): cambia 61 consultas, **20 ganan y 41 pierden**; 163 documentos entran al top 10 y 6 son gold; cambio medio −0,011 en esas consultas (con reglas: 17/44 y −0,016). Aciertos: Goebbels/1933, «since 1960» en agricultura, Tulsa/«1960s». Fallos: «World War II», «WWII» y fechas puntuales como 1949, 1421 o 2024 hacen «compatibles» documentos que mencionan la fecha pero no responden (listas de referencias, fechas citadas de pasada). Archivo: `runs/experiments/task_1a/e04/runs/e04-train-20261112T225143/temporal_diagnostic_lam0.5.json`.
- **Dev:** no se reevaluó. La configuración congelada en train es λ=0, de modo que C = B y el ranking de dev es idéntico al ya medido (B 0,3151, `e04-dev-20261112T214916`). Las señales de dev no se generaron. Los 265 extractos de dev ya están descargados por si se retoma la línea.

**Conclusión:** mejorar la extracción (LLM en lugar de reglas) amplía la cobertura y reduce algo los errores, pero no produce ganancia en ranking. El problema no parece estar solo en leer la fecha de la consulta, sino en cómo se usa: «el documento menciona una fecha compatible cerca de términos del evento» no es evidencia de que lo conteste. Cerrar esta línea; los siguientes pasos con más probabilidad de mover la métrica son (a) la recuperación de candidatos, ya que 49 casos de train y 20 de dev no tienen gold en el top 100, o (b) un juicio por pares del pasaje con LLM, de costo más alto (≈ USD 0,6–1,3) y sin garantía.

## Registro de jobs, buckets y artefactos (E04 y E05)

| Etapa | Job | Bucket en `CarlosAGDev/jobs-artifacts` | Carpeta local | Duración / costo aprox. |
| --- | --- | --- | --- | --- |
| E04 reranker, train | `6af62b060f431c4f7b565c9b` | `cloud_e04-e5955c44` | `runs/cloud_e04/e04-rerank-train-20261112T210841Z/` | 740 s, ≈ USD 0,16 |
| E04 reranker, dev | `6af631720f431c4f7b566683` | `cloud_e04-77178270` | `runs/cloud_e04/e04-rerank-dev-20261112T213632Z/` | 722 s, ≈ USD 0,16 |
| E05 humo (24 consultas) | `6af6385e5f2f1b7284b8d7d9` | `cloud_e04_llm-74f48a16` | `runs/cloud_e04_llm/e05-llm-smoke-20261112T220613Z/` | 383 s, ≈ USD 0,085 |
| E05 completo (884 consultas) | `6af63d0e0f431c4f7b56757e` | `cloud_e04_llm-4d8d7b18` | `runs/cloud_e04_llm/e05-llm-all-20261112T222613Z/` | 1.042 s, ≈ USD 0,23 |

Costo total de E04 + E05 ≈ USD 0,64 (L4 a USD 0,80/h, sujeto a facturación). Todos terminaron con código 0 y se sincronizaron.

Evaluaciones locales (`runs/experiments/task_1a/e04/runs/`): `e04-train-20261112T212248` (E04, reglas; incluye `temporal_diagnostic_lam0.5.json`), `e04-dev-20261112T214916` (E04, dev, una sola pasada), `e04-train-20261112T225106` / `…T225143` / `…T225219` (E05 con LLM: `all`, `narrow10`, `narrow10_med`; `…T225143` incluye el diagnóstico forzado). Entradas: `inputs_train`, `inputs_dev`, `inputs_train_llm_{all,narrow10,narrow10_med}` y `llm_inputs/`. Las señales LLM de dev no se generaron.

## Estado y pendientes (sin jobs por decisión del equipo)

- Hecho y guardado: E04 en train y dev; E05 en train. Resultado: el reranker (B) mejora a Gemma; la señal temporal por coincidencia de fechas no, ni con reglas ni con LLM.
- Sin lanzar: índice persistente de embeddings, juicio por pares con LLM, reranker con el evento extraído por el LLM, recuperación con variantes de consulta.
- Alternativas a evaluar sin GPU, con lo ya guardado (top 100, puntuaciones del reranker, extracciones LLM de train y dev): otras formas de combinar la señal temporal (no sumarla al puntaje sino usarla como desempate o solo en consultas de fecha puntual), filtros por tipo de pregunta (`question_type` del LLM) y análisis de los 49 + 20 casos sin gold en el top 100.
