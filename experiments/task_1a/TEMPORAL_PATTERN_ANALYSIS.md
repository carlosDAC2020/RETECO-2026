# E03b — Patrones entre consultas y evidencia temporal

Fecha: 12 de noviembre de 2026. Estado: diagnóstico ejecutado en CPU local mediante Docker; sin nuevo job de pago ni cambio del recuperador. Este análisis propone hipótesis, no acredita una mejora de nDCG.

## Alcance y reproducción

Se analizaron las 619 consultas de **train** de Economics (58) e History (561), todos sus documentos gold y los candidatos del top 10 de EmbeddingGemma 300M 512/64. Se usaron los top 100 guardados para localizar los gold. Se leyeron 701 documentos distintos de Economics y 6.991 de History para construir los pares; el corpus completo se recorrió para localizar esos IDs y calcular su hash. Dev y test no se leyeron en este análisis.

```powershell
docker compose run --rm -T dev python scripts/analyze_1a_temporal_patterns.py
```

Datos: `/data/reteco_v1_1/track1_tempo/<dominio>/` en el volumen de Docker. Resultados persistidos en el proyecto, `runs/analysis/temporal_patterns_1a/`: `summary.json`, `<dominio>_cases.jsonl` y `<dominio>_review_sample.json`. El script guarda hashes de corpus, consultas, qrels, guidance y rankings. Una nueva ejecución sobrescribe esta carpeta diagnóstica. Los JSONL contienen consultas, IDs, rangos, señales y extractos de los documentos para revisar casos sin repetir búsquedas.

Se verificó igualdad de IDs entre consultas, qrels y rankings; coincidencia entre `gold_ids` y qrels positivos; existencia de los documentos; 100 IDs únicos por ranking. Pasaron cinco comprobaciones sintéticas de las funciones de extracción y coincidencia literal. Las anotaciones `guidance` se usan exclusivamente para diagnóstico: algunas incluyen IDs gold en el plan y no se deben suministrar al recuperador ni al evaluador de relevancia.

## 1. Leer la consulta completa antes de decidir qué tiempo importa

| Señal léxica en train | Economics | History |
| --- | ---: | ---: |
| Años 1000–2099 en el encabezado | 8/58 | 62/561 |
| Años 1000–2099 en consulta completa | 26/58 | 255/561 |
| Años únicamente en el cuerpo | 18 | 193 |
| Siglos/décadas, según regex | 5 | 84 |
| Palabras de orden o límite temporal | 23 | 254 |
| Palabras de período | 20 | 274 |
| Origen/primero/comienzo | 11 | 184 |
| Cambio/comparación | 35 | 124 |

La extracción anterior de E03 solo miraba la primera línea hasta `?`: perdía los años de **211 consultas**. Este defecto pertenece a la heurística temporal; no significa que el embedding solo leyera el título. La recuperación densa usa el texto de consulta con su política de recorte para entradas largas.

Los grupos se solapan. Son detecciones por palabras, no clases temporales verificadas: `first` puede ordenar un argumento y `change` puede expresar una hipótesis sin cronología. Los años de la tabla excluyen décadas como `1970s`, fechas antiguas y otras expresiones. Por eso las cifras son cobertura de señales concretas, no la cantidad real de consultas temporales.

**La fecha mencionada no siempre es la fecha buscada.** Tres casos revisados:

| Consulta / train | Relación observada | Implicación |
| --- | --- | --- |
| History `62514_608`, presidentes que acusan de fraude | 2020 aparece como ejemplo; pide otros casos en cualquier período. Ningún gold está en top 100. | Favorecer el mismo año puede recuperar precisamente el ejemplo que la pregunta quiere superar. Hace falta reconocer el rol de la fecha y posiblemente reformular la recuperación. |
| History `77132_60`, personas esclavizadas que se opusieron a la abolición | 1865 aparece dentro de un ejemplo hipotético de diario. Un gold está en posición 91 y no menciona ese año. | Diferenciar una ilustración de una restricción obligatoria; preservar la atribución de testimonios y sus sesgos. |
| History `63632_565`, frontera norte del Imperio mongol | Contiene siglo XIII, campañas de 1260 y 1285–86, preguntas secundarias y una referencia bibliográfica de 1999. Gold en posiciones 30 y 54 aporta otros episodios del período. | Separar fecha histórica, subevento y publicación; comparar intervalos y región, no exigir igualdad de todos los números. |

## 2. Coincidir en años y palabras no distingue suficientemente la evidencia

Se comparó, dentro de cada consulta, el promedio de la señal de los gold recuperados en top 100 con el promedio de candidatos del top 10 no marcados como relevantes. Después se promedió por consulta, para que preguntas con muchos gold no dominen. Un candidato no marcado **no equivale a un negativo verdadero**.

| Subconjunto con gold en 11–100 y ninguno en top 10 | Economics | History |
| --- | ---: | ---: |
| Consultas | 17 | 120 |
| Cobertura léxica, gold / candidatos no marcados | 20,6 % / 22,3 % | 13,0 % / 30,5 % |
| Consultas con años explícitos, denominador de las dos filas siguientes | 5 | 53 |
| Cobertura de años solicitados, gold / candidatos no marcados | 20,0 % / 32,0 % | 18,1 % / 39,1 % |
| Cobertura de años con términos cercanos, gold / candidatos no marcados | 20,0 % / 20,0 % | 17,4 % / 35,2 % |

En History, en **41 de las 53 consultas** con años de ese subconjunto, el promedio de cobertura de años es mayor en candidatos no marcados. La misma dirección aparece para cobertura léxica en **117 de 120**. Esto desaconseja impulsar documentos solo porque repiten palabras o fechas; no demuestra que una menor coincidencia cause relevancia. Los candidatos fueron seleccionados por un modelo semántico, por lo que el contraste tiene sesgo de selección.

Los documentos gold de estos 120 casos también tienen menor longitud logarítmica promedio en 107 consultas. Es un posible efecto de fragmentos de evidencia frente a páginas extensas y de la agregación por máximo de fragmentos; no es una justificación para premiar documentos cortos. Hay que controlar longitud y contenido antes de atribuir causalidad.

## 3. Evidencia frente a repetición de la pregunta

En `history/63632_565`, el candidato número 1 (`history/e41359dd_79782.txt`) reproduce parte del planteamiento sobre las fronteras mongolas. En `history/63474_569`, el primero (`history/0d1e5761_80038.txt`) reproduce el pasaje de contexto sobre cazadores-recolectores. Una similitud alta puede reflejar contenido que el usuario ya conoce.

El script mide la proporción de secuencias únicas de ocho palabras de la consulta presentes literalmente en cada documento, normalizando mayúsculas y puntuación. `copy_diagnostic` registra cuántas consultas tienen candidatos que contienen al menos la mitad. Es una alarma descriptiva: un documento puede repetir la pregunta y aportar después una respuesta excelente. No eliminar páginas enteras por esa señal.

Con ese umbral, apareció algún candidato no marcado en **5/561 consultas de History** (2 con gold en top 10, 1 con gold solo en 11–100 y 2 sin gold en top 100), y en **0/58 de Economics**. No apareció un gold recuperado que superara el umbral. En los 120 fallos de top 10 de History, 25 consultas tenían mayor promedio de coincidencia literal en candidatos no marcados y 95 empataron. Es un patrón real pero minoritario bajo esta definición; no explica la mayoría de errores ni justifica una penalización general.

Hipótesis implementable: marcar los fragmentos copiados del planteamiento y evaluar cuánto contenido de evidencia añade el resto. Conservar tanto la puntuación original como la de evidencia adicional para una ablación. No usar IDs, nombres de archivo ni etiquetas gold como señales.

## 4. El tipo de relación cambia entre dominios

Las anotaciones suministradas clasifican **32/58** consultas de Economics como `trends_changes_and_cross_period`. En History predominan `event_analysis_and_localization` (**176/561**), `time_period_contextualization` (**159/561**) y `origins_evolution_comparative_analysis` (**96/561**).

Estos conteos describen las etiquetas disponibles, no una clasificación humana verificada por nosotros. Sugieren estudiar varias necesidades:

| Necesidad | Qué debería comprobar el sistema |
| --- | --- |
| Ubicar un evento | Misma entidad, mismo evento y evidencia de cuándo ocurrió. |
| Restricción antes/después/durante | Relación entre el intervalo del evento y el intervalo pedido. |
| Evolución o comparación | Evidencia que cubra las etapas solicitadas, posiblemente repartida entre documentos. |
| Origen o primer caso | Evidencia de precedencia; mencionar un caso antiguo no demuestra que sea el primero. |
| Causa dentro de un período | Explicación causal relevante para el evento, no mera coincidencia cronológica. |
| Analogía histórica | Recuperar otros eventos con la misma relación entre actores; no fijarse al año del ejemplo. |
| Duración o unidad de medida | Entender meses/años/frecuencia, incluso sin una fecha de calendario. |

En Economics `54285_184`, sobre deflación británica en 2015, tanto un gold en posición 44 como el candidato número 1 mencionan el año; el segundo incluso parece aportar una explicación pertinente. Añadir un bono por 2015 no resuelve la distinción. En `45559_224`, sobre tipos reverse repo y bonos, el gold en posición 82 alude a una decisión de junio de 2021 y no repite el 2019 pedido como inicio de una serie. Igualdad puntual tampoco expresa cobertura de una serie temporal.

## 5. Auditar etiquetas antes de aprender reglas demasiado específicas

Caso a revisar: Economics `60608_153` pregunta por la unidad temporal de remuneraciones de Eurostat. Sus dos gold, `economics/8be9e302_0326.txt` y `economics/ff240049_0327.txt`, muestran en los extractos examinados argumentos sobre duración de expansiones económicas. Es una posible inconsistencia de asociación, pendiente de confirmar con documentos completos y especificación del dataset.

En History `70229_297`, una pregunta sobre transcripciones de cartas de 1966, el candidato número 1 parece ofrecer rutas a las transcripciones, mientras un gold apunta a un archivo como fuente. Podría existir una distinción entre respuesta y fuente de evidencia, además de relevancia no exhaustivamente anotada. No modificar qrels oficiales a partir de esta observación.

La muestra de revisión es reproducible y diversa por clase anotada y resultado del recuperador, con hasta cuatro casos por grupo y dominio. Se revisaron casos ilustrativos de esa muestra; no se afirma haber validado manualmente los 619. Los extractos son ventanas de 900 caracteres elegidas por coincidencia léxica, no evidencias semánticas garantizadas. Los datos completos permiten continuar la auditoría.

## Propuesta E04: interpretar la necesidad y puntuar evidencia

Flujo propuesto:

```text
Consulta completa
  → entidades + evento buscado + tipo de respuesta
  → expresiones temporales con su rol y fragmento de origen
  → Gemma recupera candidatos
  → candidato aporta evidencia del evento y satisface la relación temporal
  → combinación suave con similitud original
  → ranking evaluado por consulta y dominio
```

Representación de consulta sugerida: `target_event`, `entities`, `intent`, `time_constraints[]` (expresión, rol, intervalo si resoluble, confianza y offsets), `context_examples[]`, `evidence_needed`. Roles de tiempo: restricción objetivo, ejemplo, contexto, publicación o desconocido. Si falta una referencia para «actualmente», conservar la incertidumbre; no anclar automáticamente al día de ejecución.

Representación por candidato: `event_match`, `temporal_relation` (compatible, incompatible o desconocida), `answer_support`, `query_copy_fraction`, `evidence_spans`, `confidence`. El evaluador debe poder dejar una relación como desconocida. Separar fecha del hecho de fecha de publicación y permitir documentos útiles sin fechas explícitas. Una contradicción con la premisa del usuario puede ser evidencia útil, no motivo de exclusión.

La extracción y normalización de expresiones temporales tiene herramientas como [HeidelTime](https://aclanthology.org/S10-1071/). La relación entre eventos exige otra capa: [Huang et al., ACL 2023](https://aclanthology.org/2023.acl-long.536/) estudian relaciones mediante puntos de inicio y final de eventos. Esa investigación sustenta la distinción entre normalizar fechas y razonar sobre relaciones; no demuestra que su implementación vaya a mejorar RETECO.

### Próximo experimento y criterio de avance

1. Construir una pequeña rúbrica de revisión con positivos y candidatos no marcados, incluyendo aciertos, los 137 fallos de top 10 y los 49 fallos sin gold en top 100. No entrenar exclusivamente con fallos. Auditar los casos dudosos por separado, conservando las métricas oficiales intactas.
2. Prototipar extracción estructurada desde **query solamente** con un modelo abierto y guardar caché, modelo/revisión, prompt y evidencia textual. Para evaluar consulta–documento, suministrar solo esos textos; excluir `gold_answers`, `gold_ids`, guidance y anotaciones gold del prompt y de las entradas del sistema.
3. Ablaciones en train: Gemma original; coincidencia temporal con consulta completa; reordenador semántico de evidencia; el mismo con señales de relación temporal; finalmente señal de repetición. Así distinguimos mejora semántica de contribución temporal. Las reglas de repetición y longitud siguen siendo hipótesis.
4. Usar particiones internas de train agrupando consultas equivalentes o documentos fuente compartidos cuando se detecten; elegir parámetros sin dev. Para un argumento de transferencia entre dominios, probar fijar en Economics y validar en History, y viceversa. Solo dos dominios no acreditan generalización a los 13.
5. Congelar una configuración y contrastar con dev, reconociendo que dev ya se ha examinado en experimentos anteriores. Informar nDCG@10, Recall@10, métricas por dominio y por intención, consultas que ganan/pierden, intervalos bootstrap pareados y costo. Un reranker que solo permuta top 100 no cambia Recall@100; los 49 fallos de candidatos requieren una prueba distinta de recuperación o reformulación.

No se lanzó E04 ni se seleccionó todavía un modelo, presupuesto o prompt definitivo. Se recomienda comenzar con el rol de las fechas y la evidencia que aporta cada fragmento, antes de añadir un filtro temporal rígido.
