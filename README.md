# bc_pibot_intent_setfit

Clasificador multitarea para routing de preguntas macroeconómicas. Usa un **encoder compartido** con **5 cabezas clasificadoras binarias** independientes entrenadas de forma conjunta.

## Arquitectura

```
Texto → [Encoder multilingual-mpnet-base-v2 (278M params, 768 dim)]
              │
              ├── macro_cls:       Linear(768,384) → ReLU → Dropout(0.3) → Linear(384,2) → {1, 0}
              ├── scope_cls:       Linear(768,384) → ReLU → Dropout(0.3) → Linear(384,2) → {1, 0}
              ├── data_cls:        Linear(768,384) → ReLU → Dropout(0.3) → Linear(384,2) → {1, 0}
              ├── metodologia_cls: Linear(768,384) → ReLU → Dropout(0.3) → Linear(384,2) → {1, 0}
              └── calendario_cls:  Linear(768,384) → ReLU → Dropout(0.3) → Linear(384,2) → {1, 0}
```

| Cabeza | `1` | `0` |
|--------|-----|-----|
| `macro` | Pregunta macroeconómica (PIB, IMACEC, IPC, inflación, dólar, TPM…) | Saludos, off-topic |
| `scope` | Sobre IMACEC o PIB | Otro ámbito macro (inflación, IPC, dólar, desempleo…) |
| `data` | Pide un dato/valor/cifra | Lo demás |
| `metodologia` | Pregunta metodológica (qué es, cómo se calcula) | Lo demás |
| `calendario` | Calendario de publicación (cuándo se publica, próxima fecha) | Lo demás |

Las cabezas son independientes: una misma pregunta activa varias a la vez. Ejemplo: "cuando se publica el ipc" → `macro=1, scope=0, data=0, metodologia=0, calendario=1`.

## Datasets

En `data/` deben existir 5 CSVs binarios con columnas `text` y `label` (`1`/`0`):

| Archivo | Ejemplos | Distribución |
|---------|----------|--------------|
| `dataset_macro.csv` | 2088 | 1923 pos, 165 neg |
| `dataset_scope.csv` | 1923 | 1660 pos, 263 neg |
| `dataset_data.csv` | 1734 | 961 pos, 773 neg |
| `dataset_metodologia.csv` | 1753 | 319 pos, 1434 neg |
| `dataset_calendario.csv` | 1753 | 154 pos, 1599 neg |

Los CSVs se generan desde los datasets legados (`data/legacy/`) más ejemplos sintéticos con:

```bash
python scripts/build_datasets.py
```

## Instalación

```bash
python -m venv .venv
.venv\Scripts\activate   # Windows
# source .venv/bin/activate  # Linux/Mac
pip install -r requirements.txt
```

### GPU (opcional)

```bash
pip install --upgrade torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

## Entrenamiento

### Comando de entrenamiento

```bash
python -m src.main train `
  --model-name sentence-transformers/paraphrase-multilingual-mpnet-base-v2 `
  --data-dir data `
  --output-dir models/artifacts `
  --device cuda `
  --val-size 0.1 `
  --test-size 0.1 `
  --epochs 25 `
  --batch-size 16 `
  --lr-encoder 8e-6 `
  --lr-heads 4e-4 `
  --weight-decay 0.05 `
  --task-weight metodologia=1.5 `
  --task-weight calendario=2.0 `
  --patience 5 `
  --seed 42
```

### Parámetros clave

| Parámetro | Default | Descripción |
|-----------|---------|-------------|
| `--model-name` | `paraphrase-multilingual-MiniLM-L12-v2` | Encoder sentence-transformers |
| `--epochs` | `3` | Máximo de épocas (early stopping puede cortar antes) |
| `--lr-encoder` | `2e-5` | Learning rate del encoder |
| `--lr-heads` | `1e-3` | Learning rate de las cabezas |
| `--weight-decay` | `0.01` | Regularización L2 |
| `--task-weight` | `1.0` por tarea | Repetible, formato `TAREA=PESO` (subir para tareas desbalanceadas) |
| `--patience` | `5` | Épocas sin mejora antes de parar (0 = desactivado) |
| `--min-delta` | `0.001` | Mejora mínima en val F1 para resetear patience |

### Early stopping

El trainer monitorea el **promedio de F1-macro** de las 5 tareas sobre validación. Si no mejora en `--patience` épocas consecutivas:
1. Detiene el entrenamiento
2. Restaura los pesos del mejor epoch

Esto permite usar `--epochs 20` sin riesgo de sobreajuste: el modelo se queda con la mejor versión.

## Evaluación

```bash
python -m src.main evaluate --artifact-dir models/artifacts --data-dir data --split test --device cuda
```

## Test por texto

```bash
python -m src.main test --artifact-dir models/artifacts --text "cuanto crecio el pib" --device cuda
```

Múltiples textos:

```bash
python -m src.main test --artifact-dir models/artifacts --text "cuanto crecio el pib" --text "como se calcula el imacec"
```

Desde archivo (una línea por texto):

```bash
python -m src.main test --artifact-dir models/artifacts --texts-file data/texts_for_test.txt
```

## Modo interactivo

```bash
python -m src.main interactive --artifact-dir models/artifacts --device cuda
```

## Subir a Hugging Face

### Setup (una vez)

```bash
pip install huggingface-hub
huggingface-cli login
```

### Upload

```bash
python -m src.main upload --artifact-dir models/artifacts --repo-id BCCh/pibot-intent-router --clean-repo
```

Con token explícito (CI):

```bash
python -m src.main upload --artifact-dir models/artifacts --repo-id BCCh/pibot-intent-router --hf-token $HF_TOKEN --clean-repo
```

`--clean-repo` elimina archivos previos en HF que no estén en la subida actual.

## Artefactos generados

En `models/artifacts/`:

```
encoder/              # Encoder sentence-transformers serializado
heads.pt              # Pesos de las 5 cabezas clasificadoras
label2id.json         # Mapeo label → id por tarea
id2label.json         # Mapeo id → label por tarea
train_config.json     # Configuración usada en entrenamiento
```

## Despliegue en endpoint

Para Hugging Face Inference Endpoints, además de los artefactos se necesita un `handler.py` y `requirements.txt` en el repo para que el endpoint sepa inicializar y ejecutar la predicción multitarea.
