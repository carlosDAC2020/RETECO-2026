# Evidencia de evento y período en el top 100 de 1a

14 de noviembre de 2026. Revisión exploratoria realizada por Codex en 30 consultas y 60 pasajes de entrenamiento de RETECO v1.1. Las anotaciones son juicios sobre lo que aporta el fragmento, con un solo revisor y pendientes de cotejo por el equipo. El experimento usa los rankings guardados y no estima nDCG de un modelo nuevo.

Se seleccionaron 15 consultas de Economics y 15 de History. Cada dominio aporta cinco casos en cada grupo según Gemma: gold en los diez primeros, gold solo entre 11 y 100, y ningún gold en los cien. Se priorizaron hasta cuatro consultas con objetivo temporal identificado por E04 por grupo; hubo 19 en total. La señal de E04 se usó para muestrear. Por consulta se revisó el gold mejor colocado por la mezcla Gemma + BGE si lo había, y el candidato no marcado mejor colocado. Si faltaba gold en el top 100 se revisaron los dos primeros de la mezcla. Se conservaron las ventanas que puntuó BGE en E04 para comparar los mismos fragmentos. La selección está enriquecida con fallos y relevantes, así que sus proporciones no estiman frecuencias del dataset completo.

Cada anotación tiene dos ejes y una justificación. `direct` aporta evidencia específica sobre lo preguntado, incluso si la respuesta necesita otros pasajes. `partial` aporta contexto, cubre solo parte de la necesidad o repite el planteamiento. `none` carece de evidencia pertinente. `compatible` sitúa lo descrito en el período relevante, `wrong` sitúa la evidencia comparada en otro período, `unknown` deja la relación sin resolver y `not_required` indica que la pregunta no exige un intervalo de calendario concreto. Etiquetar la compatibilidad por separado permite reconocer un pasaje del período correcto con evidencia parcial o ajena al evento.

| Resultado de la revisión | Total |
| --- | ---: |
| Eventos con evidencia directa / parcial / ausente | 21 / 36 / 3 pares |
| Tiempo compatible / distinto / desconocido / sin calendario requerido | 30 / 4 / 10 / 16 pares |
| Evidencia directa y compatible | 16 pares |
| De esos 16, sin marca de relevancia oficial | 10 pares |
| Consultas con un único pasaje directo y compatible entre los dos leídos | 10 |
| Gemma / mezcla Gemma + BGE sitúa ese pasaje por encima del otro | 8/10 / 7/10 |

Los últimos conteos son acuerdos de orden para dos pasajes por consulta, no métricas de recuperación. Las discrepancias con gold requieren un segundo juicio y no cambian los qrels. Ocho consultas carecían de una restricción de calendario concreta según esta revisión, incluso cuando la pregunta trataba una duración o tenía un año como ejemplo.

- **History `70945_246`.** Sobre las hombreras soviéticas de 1943, el pasaje del puesto 1 de la mezcla describe el cambio inverso tras la revolución. El del puesto 6 vincula la reintroducción de las hombreras en 1943 con el restablecimiento del cuerpo de oficiales.
- **History `63632_565`.** El puesto 1 de la mezcla repite el planteamiento sobre las fronteras mongolas. El puesto 28 aporta evidencia sobre presencia y administración en el Amur en el siglo XIII. Ambos coinciden en el período.
- **Economics `54285_184`.** Los dos pasajes aportan información sobre 2015. El primero de la mezcla está sin marca y ofrece una explicación directa de la deflación británica; el gold en el puesto 13 aporta evidencia específica de la caída de precios de alimentos. Los dos pueden ser útiles en grados distintos.

Encontramos cuatro pares con período alternativo claro. Todos aportan evidencia parcial y también difieren del evento o aspecto exacto de la consulta. Con estos cuatro pares no tenemos todavía controles suficientes de *mismo evento, otro período* para atribuir a un clasificador una mejora específicamente temporal. La próxima ampliación debería buscar ese contraste deliberadamente en los rankings completos y reunir una segunda revisión de positivos y dudosos. Con pares suficientes, el piloto comparará la mezcla de E04, un cross-encoder con aprendizaje de evidencia temática y ese mismo modelo con supervisión temporal, sobre consultas separadas de train y luego con una configuración congelada en dev. Las entradas serán texto de consulta y pasaje. Gold y qrels se reservarán para selección de ejemplos, supervisión de train y evaluación.

La muestra incluye casos en los que ningún gold estaba entre los candidatos para examinar ejemplos de la búsqueda inicial. El clasificador posterior se evaluará sobre los mismos 100 candidatos, así que ampliar Recall@100 sigue siendo un experimento de recuperación aparte.

Reproducción desde el proyecto:

```powershell
docker compose run --rm -T dev python scripts/sample_1a_event_time_review.py
docker compose run --rm -T dev python scripts/summarize_1a_event_time_review.py
```

La primera orden guarda `runs/analysis/event_time_review_1a/sample.jsonl` con consultas, pasajes, rangos e IDs. Las [60 anotaciones](event_time_review_labels.tsv) están en la carpeta del experimento. La segunda orden comprueba que las etiquetas correspondan a la muestra exacta y escribe `runs/analysis/event_time_review_1a/summary.json` con los conteos y comparaciones. La revisión usó Docker local y rankings existentes. El clasificador temporal queda pendiente de ajuste y evaluación.
