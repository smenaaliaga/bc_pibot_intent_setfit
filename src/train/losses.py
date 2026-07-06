from typing import Dict


def get_task_weight(task_name: str, config: object) -> float:
    weights: Dict[str, float] = getattr(config, "task_weights")
    return float(weights.get(task_name, 1.0))


def get_task_weights(config: object) -> Dict[str, float]:
    return {task: float(weight) for task, weight in getattr(config, "task_weights").items()}
