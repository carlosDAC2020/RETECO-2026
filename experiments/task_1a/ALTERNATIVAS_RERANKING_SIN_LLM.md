# Alternativas de reranking temporal sin LLM ni reglas fijas

Anotado el 12 de noviembre de 2026 tras E04/E05. Es una lista de ideas e investigación, **no se ha implementado ni medido nada de esto**. Restricción del equipo: nada de LLM en inferencia ni de reglas estáticas (regex y similares). No se lanzó ningún job.

## Punto de partida (qué ya sabemos)

- B (Gemma + `bge-reranker-v2-m3`, 50/50) es lo único que mejoró: nDCG@10 macro 0,2721 train / 0,3151 dev (Economics+History). Ver [E04_PILOT.md](E04_PILOT.md).
- La señal temporal por reglas (E04) y por LLM (E05) eligió λ=0 en train.
- Los fallos que vimos: períodos amplios («WW2», «siglo XVIII») hacen «compatible» a casi todo, y documentos de la época que no tratan el evento.
- Techo de recuperación: 49 (train) y 20 (dev) consultas sin gold en el top 100; ningún reranker lo arregla.

## Alternativas, por orden de ajuste

1. **Reentrenar el cross-encoder con negativos temporales duros.** LoRA sobre `bge-reranker-v2-m3` con pares consulta–gold de train frente a negativos del top 100 de Gemma que comparten fecha/período pero no son gold. Validación cruzada de 5 particiones como en E04. Necesita un job pequeño en L4. Riesgo: pocos datos.
2. **Learning-to-rank con rasgos temporales continuos (CPU).** LambdaMART/LightGBM sobre el top 100: coseno Gemma, score del reranker, BM25, distancia en años consulta–documento, solapamiento suave de intervalos (núcleo gaussiano, estilo Q-TIE), densidad de fechas del documento, amplitud del período de la consulta, histograma de años del documento. El modelo aprende el peso en vez de fijar λ a mano. Es lo más barato de probar.
3. **Puntuación por oraciones con fecha.** Dividir el documento en oraciones, quedarse con las que tienen expresión temporal y puntuarlas contra el evento de la consulta con un cross-encoder pequeño (MiniLM-L12). Score del documento = máximo. Para consultas de orden («antes de», «después de»), alineación monótona por programación dinámica (paper 2611.04343).
4. **Etiquetador temporal neuronal** (en lugar de regex/HeidelTime) para alimentar 2 y 3: taggers BERT tipo `temporal_tagger_BERT_tokenclassifier` (TempEval/TimeBank) en Hugging Face. Verificar nombre exacto y calidad sobre texto de Stack Exchange antes de confiar; no se comprobó.
5. **Clasificador de intención temporal de la consulta** (BERT pequeño): punto / intervalo estrecho / período amplio / sin restricción, o las clases de TEMPO (when, duration, order, before_after, ongoing_status, period_definition, timeline). Decide cuándo aplicar la señal.
6. **Mejorar el recall.** Ajuste contrastivo LoRA del bi-encoder con train (estilo TMRL: subespacio temporal + pérdida contrastiva), BGE-M3 multi-vector/sparse como recuperador alterno y fusión, y revisar qué es DiVeR (mejor sistema de TEMPO).

## Descartadas o con reservas

- **Embeddings temporales con timestamp del documento** (TempRetriever, T-Ret, Q-TIE en su configuración principal): asumen fecha de publicación por documento; TEMPO no la tiene. Solo sirven con «focus time» estimado del texto.
- **Difficulty-Gated Fusion** (2608.08940): +2,3 a +6,3 puntos en TEMPO, pero las vistas de la consulta las genera GPT-4o.
- **NLI / relaciones temporales evento–evento** (MATRES, TimeBank-Dense): modelos de noticias limpias, poco fiables aquí.

## Papers y datos relevantes

| Paper | Qué aporta | LLM en inferencia | Código |
| --- | --- | --- | --- |
| [TEMPO, 2601.09523](https://arxiv.org/html/2601.09523) | Benchmark: 13 dominios, 1.730 consultas. Mejor: DiVeR 32,0 nDCG@10 / 71,4 % TC@10; E5 30,4, SFR 30,0, ReasonIR 27,2 | — | github.com/tempo-bench/Tempo |
| [Q-TIE, 2609.23880](https://arxiv.org/html/2609.23880) | Intervalo `<inicio, fin>` de la consulta con Qwen3-0.6B + LoRA; núcleo gaussiano con el timestamp del documento; fusión S_sem + λ·log S_temp | Solo un modelo pequeño para la consulta | github.com/ssoy0701/Q-TIE (no verificado) |
| [Timeline-constrained retrieval, 2611.04343](https://arxiv.org/html/2611.04343) | BM25 top 250 + cross-encoder MiniLM-L12 oración×afirmación + alineación DP monótona; MRR@10 0,70 vs 0,48 BM25 (50 consultas, ReliefWeb) | No (GPT-5.2 solo offline) | «se publicará» |
| [TMRL, 2601.05549](https://arxiv.org/abs/2601.05549) | Encoder <600M con LoRA + Matryoshka + subespacio temporal; sin LLM al recuperar; nDCG@10 68,4 vs 63,0 TempRetriever (TNP) | No | github.com/LouisDo2108/TMRL (no revisado) |
| [TempRetriever, 2502.21024](https://arxiv.org/html/2502.21024v2) | Embeddings de fecha fusionados con BERT; negativos del mismo/otro año; entrenado en ArchivalQA y ChroniclingAmericaQA | No | — |
| [Difficulty-Gated Fusion, 2608.08940](https://arxiv.org/abs/2608.08940) | Fusión de vistas con gate MLP de ~1.000 parámetros; evaluado en TEMPO | Sí, offline (GPT-4o) para las vistas | — |
| [T-Ret](https://dl.acm.org/doi/10.1145/3799830.3799874), [TimelyRAG, 2609.11572](https://arxiv.org/pdf/2609.11572), [MRAG, 2412.15540](https://arxiv.org/html/2412.15540) | Reranking semántico-temporal; solo se vieron títulos/resúmenes de búsqueda | — | — |

TEMPO: quitar el contenido temático de la consulta baja DiVeR de 32,0 a 17,7; la clase más difícil es «Trends & Cross-Period Comparison» (DiVeR 23,9); ~30 % de las consultas cross-period tienen cobertura incompleta incluso en los mejores sistemas.

**Fiabilidad de lo anotado:** el resumen de TEMPO, de TMRL y de TempRetriever se hizo leyendo solo la parte inicial de cada paper; cifras y tablas vienen en parte de resúmenes de modelo y conviene verificarlas contra el PDF. Los repositorios de Q-TIE y TMRL se leyeron en el abstract, no se abrieron. Q-TIE tiene una contradicción sin resolver sobre si publica código. T-Ret, TimelyRAG y MRAG no se leyeron.

## Plan sugerido (pendiente de aprobación)

1. **2 + 4** en CPU sobre los rankings guardados, con CV de 5 particiones en train y una sola pasada en dev (como E04).
2. Si hay señal, **1** con un job pequeño.
3. **6** en paralelo para el techo de recall.

Ver [PLAN.md](PLAN.md) y la decisión de no lanzar jobs sin pedirlo y sin estimar alcance y costo antes.
