from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict

TASKS = ("macro", "scope", "data", "metodologia", "calendario")


def default_task_weights() -> Dict[str, float]:
    return {task: 1.0 for task in TASKS}


@dataclass(frozen=True)
class DataConfig:
    data_dir: Path = Path("data")
    text_col: str = "text"
    label_col: str = "label"
    val_size: float = 0.2
    test_size: float = 0.1
    random_state: int = 42

    def task_file(self, task: str) -> Path:
        return self.data_dir / f"dataset_{task}.csv"


@dataclass(frozen=True)
class TrainConfig:
    model_name: str = "paraphrase-multilingual-MiniLM-L12-v2"
    max_length: int = 128
    epochs: int = 3
    batch_size: int = 16
    lr_encoder: float = 2e-5
    lr_heads: float = 1e-3
    weight_decay: float = 0.01
    task_weights: Dict[str, float] = field(default_factory=default_task_weights)
    device: str = "cpu"
    output_dir: Path = Path("artifacts")
    seed: int = 42
    patience: int = 5
    min_delta: float = 0.001
