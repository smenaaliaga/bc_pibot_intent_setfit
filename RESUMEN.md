# Resumen del proyecto — `bc_pibot_intent_setfit`

## ¿Qué es?

Un **clasificador multitarea de texto** para enrutar (routing) preguntas
macroeconómicas dirigidas a un asistente conversacional (PiBot, del Banco
Central). Dado el texto de una pregunta, el modelo decide **simultáneamente**
cinco cosas que permiten saber cómo responderla.

## Las 5 tareas (todas binarias)

| Cabeza | `1` | `0` |
|--------|-----|-----|
| `macro` | Pregunta macroeconómica (PIB, IMACEC, IPC, inflación, dólar, TPM…) | Saludos, off-topic |
| `scope` | Sobre IMACEC o PIB | Otro ámbito macro (inflación, IPC, dólar, desempleo…) |
| `data` | Pide un dato/valor/cifra | Lo demás |
| `metodologia` | Pregunta metodológica (qué es, cómo se calcula) | Lo demás |
| `calendario` | Calendario de publicación (cuándo se publica, próxima fecha) | Lo demás |

Las cabezas son independientes: una misma pregunta puede activar varias.
Ejemplo: "cuando se publica el ipc" → `macro=1, scope=0, calendario=1`.

## Arquitectura

Un **encoder compartido** (sentence-transformers, por defecto
`multilingual-mpnet-base-v2`, 768 dim) convierte el texto en un embedding, y
sobre ese embedding se montan **5 cabezas clasificadoras binarias independientes**,
cada una con la estructura `Linear(768,384) → ReLU → Dropout(0.3) → Linear(384, 2)`.

```
Texto → Encoder compartido → embedding (768)
                                 ├── cabeza macro       → {1, 0}
                                 ├── cabeza scope       → {1, 0}
                                 ├── cabeza data        → {1, 0}
                                 ├── cabeza metodologia → {1, 0}
                                 └── cabeza calendario  → {1, 0}
```

El encoder se entrena de forma conjunta con las cinco cabezas.

## Entrenamiento

- **Datos**: 5 CSVs binarios en `data/` (`dataset_macro.csv`, `dataset_scope.csv`,
  `dataset_data.csv`, `dataset_metodologia.csv`, `dataset_calendario.csv`), cada
  uno con columnas `text` y `label` (`1`/`0`). Se generan desde `data/legacy/`
  con `python scripts/build_datasets.py`.
- **Pérdida multitarea** con pesos configurables por tarea
  (`--task-weight TAREA=PESO`, repetible) para compensar el desbalance de clases.
- **Early stopping**: monitorea el promedio del F1-macro de las 5 tareas sobre
  validación; si no mejora en `--patience` épocas, detiene y restaura los pesos
  del mejor epoch.

## Interfaz de línea de comandos (`python -m src.main`)

| Comando | Función |
|---------|---------|
| `train` | Entrena el modelo multitarea y guarda artefactos |
| `evaluate` | Evalúa sobre el split `val` o `test` |
| `test` | Predice sobre uno o más textos sueltos / archivo |
| `interactive` | Bucle interactivo de predicción |
| `qa` | Consola QA con top-k |
| `upload` | Sube los artefactos a Hugging Face Hub |

## Artefactos generados (`models/artifacts/`)

- `encoder/` — encoder sentence-transformers serializado
- `heads.pt` — pesos de las 5 cabezas
- `label2id.json` / `id2label.json` — mapeos de etiquetas por tarea
- `train_config.json` — configuración de entrenamiento usada

## Estructura del código (`src/`)

| Módulo | Responsabilidad |
|--------|-----------------|
| `main.py` | CLI y orquestación de comandos |
| `config/schema.py` | Dataclasses de configuración (datos y entrenamiento) |
| `data/` | Carga de CSVs, mapeo de etiquetas y splits por tarea |
| `model/` | Encoder compartido, cabezas y modelo multitarea |
| `train/` | Trainer multitarea y funciones de pérdida |
| `eval/` | Métricas (F1-macro por tarea) |
| `infer/` | Predicción, modo interactivo y consola QA |
| `serialization/` | Guardado y carga de artefactos |
| `hub/` | Subida a Hugging Face |

## Despliegue

Los artefactos pueden subirse a Hugging Face Hub. Para *Inference Endpoints* se
necesita además un `handler.py` y un `requirements.txt` que inicialicen el
encoder + cabezas y ejecuten la predicción multitarea.
