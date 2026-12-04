# Experimentos de 1a: recuperación temporal

Este espacio organiza el trabajo de 1a. La configuración, el auditor y un fragmentador experimental están preparados; **los recuperadores nuevos todavía no están implementados ni medidos**. Hay un job de auditoría de longitudes en ejecución; no se han generado embeddings con el modelo.

Para retomar el proyecto en otra sesión, empieza por el [estado y plan de implementación](PLAN.md), que reúne decisiones, hallazgos, limitaciones y próximos pasos.

## Datos y almacenamiento

| Elemento | Ruta dentro de Docker | Función |
| --- | --- | --- |
| Corpus y consultas oficiales v1.1 | `/data/reteco_v1_1/track1_tempo/<dominio>/` | `documents.jsonl`, `examples_train.jsonl`, `examples_dev.jsonl` y qrels correspondientes. |
| Índices derivados | `/data/experiments/task_1a/indexes/` | Volumen Docker `reteco_data`; reservar por modelo, revisión y dominio. No son los datos originales. |
| Resultados experimentales | `/workspace/runs/experiments/task_1a/` | En la carpeta local del proyecto y excluidos de Git. |
| Baseline ya medido | `/workspace/runs/cloud/bm25-full-20261110T010737Z/baseline/` | Lectura de rankings y métricas originales; no modificar. |

El volumen Docker no viaja automáticamente a otro equipo o a un job: allí se descarga v1.1 o se copia el corpus, y los índices deben copiarse o reconstruirse. Los resultados de `runs/` deben copiarse o sincronizarse por separado. En la nube usar almacenamiento persistente y registrar la ruta efectiva en cada manifiesto. No guardar tokens en configuraciones ni resultados.

## Secuencia de experimentos

| ID | Sistema propuesto | Estado |
| --- | --- | --- |
| E00 | BM25 del starter kit, ya ejecutado | Disponible; dev macro nDCG@10 0,1147 para 13 dominios. |
| E01 | EmbeddingGemma: búsqueda semántica | Planeado, no implementado. |
| E02 | BM25 + EmbeddingGemma, con fusión de rankings | Planeado, no implementado. |
| E03 | Reordenamiento de candidatos con señales temporales o cross-encoder | E03 (años explícitos) sin mejora; E04/E05 (reranker + señal temporal con reglas y con LLM): el reranker mejora a Gemma, la señal temporal no. Ver `E04_PILOT.md`. |

Empezar con `iota/train` como prueba de funcionamiento y después ampliar a dominios representativos, sin interpretar sus resultados como la media de los 13 dominios. Desarrollar en train y comparar en dev con el mismo conjunto de dominios, qrels y métrica. Como ya se consultó dev para la línea base, no es una evaluación completamente intacta. Mantener las consultas dentro de su dominio; la búsqueda se hace contra el corpus completo de ese dominio.

Cada corrida futura debe registrar al menos: ID, fecha UTC, código y configuración, revisión del dataset y modelo, dominio y split, prompts de embeddings, tratamiento de documentos largos, dependencias y hardware, duración, ranking TREC por dominio, métricas y errores. Nunca reutilizar una carpeta para dos corridas. El ID del documento devuelto debe ser el original; si se trocean documentos, unir los fragmentos al documento original antes de evaluar. Usar `qrels` exclusivamente para evaluar y no como entrada del recuperador.

## Modelo elegido

[`google/embeddinggemma-300m`](https://huggingface.co/google/embeddinggemma-300m) está fijado a la revisión indicada en `config.toml`. La ficha recomienda prefijos distintos para consulta y documento; están guardados en esa configuración. Los vectores de 768 dimensiones y similitud coseno son la configuración inicial propuesta. La entrada tiene un máximo de 2048 tokens, incluyendo prefijo y tokens especiales.

Para probar el tratamiento de documentos largos, `scripts/task_1a_chunking.py` divide el texto en ventanas de **512 tokens**, con solapamiento de **64**; vuelve a contar cada fragmento con el prefijo y verifica el límite. Cada fragmento mantiene el ID y los offsets del documento original. La propuesta de agregación para el futuro recuperador es usar el mayor puntaje de sus fragmentos y entregar un único ID por documento. Estos valores son un punto de partida, no un resultado de calidad ya medido. Documentos extremos pueden producir miles de fragmentos; medir el costo de indexación antes de procesarlos todos.

El modelo requiere aceptar los términos de Google en Hugging Face y tener acceso con el token de la cuenta. Se comprobó el acceso a su configuración y tokenizador con el token de la cuenta. Hay un entorno experimental en `/data/experiments/task_1a/venv`, con `sentence-transformers==5.2.3`; depende de la imagen base y requiere `PYTHONPATH=/opt/venv/lib/python3.12/site-packages`. Esto es una prueba local, todavía no un entorno congelado y portátil para nube. No pegar credenciales en archivos de configuración.

Para medir las longitudes exactas de los documentos y preguntas con el tokenizador fijado, una vez descargado en la caché:

```powershell
docker compose run --rm -T dev python scripts/audit_1a_lengths.py
```

Los informes por dominio se guardan en `runs/experiments/task_1a/lengths/` y se conservan al reanudar. Las longitudes incluyen el prefijo apropiado y tokens especiales; los percentiles se calculan por dominio. El script no indexa ni genera embeddings.

## Verificar el entorno y preparar carpetas

Desde PowerShell en la raíz del proyecto:

```powershell
docker compose run --rm -T dev python scripts/prepare_task_1a.py
```

El comando comprueba los archivos de los 13 dominios, la configuración y el baseline; prepara las carpetas de índices y resultados y escribe un informe de inventario con fecha en `runs/experiments/task_1a/audits/`. No indexa, no descarga modelos y no ejecuta experimentos. La carpeta `configs/` del proyecto puede ampliarse más adelante si otros retos comparten configuraciones; este archivo contiene la configuración específica de 1a.

Una corrida futura usará una estructura como:

```text
runs/experiments/task_1a/
├── audits/<fecha>.json
└── runs/<fecha>_<id-experimento>/
    ├── manifest.json
    ├── rankings/<dominio>_<split>.trec
    ├── metrics/<dominio>_<split>.json
    └── logs/
```

Las métricas existentes se consultan en `runs/analysis/report.md`. La métrica principal es `ndcg_cut_10` mediante `pytrec_eval`, con media por dominio y luego media entre dominios; registrar también Recall@10 y, cuando sea posible, recall del conjunto de candidatos antes de reordenar. La comprobación oficial de formato debe aplicarse antes de enviar resultados.
