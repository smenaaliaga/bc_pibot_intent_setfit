from src.config.schema import TASKS
from src.infer.predict import predict_all_tasks, predict_all_tasks_detailed


class DummyEncoder:
    def encode(self, texts, convert_to_tensor=True):
        import torch

        return torch.ones((len(texts), 4), dtype=torch.float)


class DummyModel:
    def __call__(self, task, embedding):
        import torch

        if task == "macro":
            return torch.tensor([[0.1, 0.9]], dtype=torch.float)
        return torch.tensor([[0.8, 0.2]], dtype=torch.float)


def _binary_id2label():
    return {task: {0: "0", 1: "1"} for task in TASKS}


def test_predict_all_tasks_smoke():
    result = predict_all_tasks("hola", DummyEncoder(), DummyModel(), _binary_id2label())
    assert set(result.keys()) == set(TASKS)
    assert result["macro"]["label"] == "1"
    assert "label" in result["scope"] and "score" in result["scope"]


def test_predict_all_tasks_detailed_smoke():
    result = predict_all_tasks_detailed("hola", DummyEncoder(), DummyModel(), _binary_id2label(), top_k=3)
    assert set(result.keys()) == set(TASKS)
    assert "top_k" in result["calendario"]
    assert len(result["calendario"]["top_k"]) >= 1
