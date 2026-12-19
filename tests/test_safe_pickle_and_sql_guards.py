import os
import pickle
import tempfile

import pytest

from src.agents.agent_task_memory import AgentTaskMemory
from src.data.numpy_processor import DataProcessor
from src.infra.safe_pickle import load_restricted_pickle
from src.models.numpy_neural_network import SimpleNeuralNetwork
from src.models.sentiment_classifier import SentimentClassifier
from src.quantum.quantum_neural_networks import QuantumNeuralNetwork


class _ReduceBomb:
    def __reduce__(self):
        return (os.system, ("echo pwned",))


def _write_payload(payload) -> str:
    handle = tempfile.NamedTemporaryFile(suffix=".pkl", delete=False)
    handle.close()
    with open(handle.name, "wb") as fh:
        pickle.dump(payload, fh)
    return handle.name


def test_restricted_pickle_rejects_reduce_bomb():
    path = _write_payload(_ReduceBomb())
    try:
        with open(path, "rb") as fh:
            with pytest.raises(pickle.UnpicklingError, match="untrusted global"):
                load_restricted_pickle(fh)
    finally:
        os.remove(path)


def test_model_loaders_reject_reduce_bomb():
    path = _write_payload(_ReduceBomb())
    try:
        with pytest.raises(pickle.UnpicklingError):
            SimpleNeuralNetwork.load(path)
        with pytest.raises(pickle.UnpicklingError):
            DataProcessor().load_processor(path)
        classifier = SentimentClassifier()
        with pytest.raises(pickle.UnpicklingError):
            classifier.load_model(path)
        qnn = QuantumNeuralNetwork([2, 2, 1])
        with pytest.raises(pickle.UnpicklingError):
            qnn.load_model(path)
    finally:
        os.remove(path)


def test_safe_roundtrip_still_loads_numpy_model_and_processor():
    model = SimpleNeuralNetwork(input_size=3, hidden_sizes=[2], output_size=1)
    processor = DataProcessor()
    _, stats = processor.scale_features([[0.0, 1.0, 2.0], [2.0, 3.0, 4.0]])
    with tempfile.TemporaryDirectory() as tmp:
        model_path = os.path.join(tmp, "model.pkl")
        proc_path = os.path.join(tmp, "proc.pkl")
        model.save(model_path)
        processor.save_processor(stats, proc_path)
        loaded = SimpleNeuralNetwork.load(model_path)
        loaded_stats = processor.load_processor(proc_path)
    assert loaded.input_size == 3
    assert "mean" in loaded_stats


def test_ensure_column_rejects_non_whitelisted_identifiers(tmp_path):
    memory = AgentTaskMemory(db_path=str(tmp_path / "tasks.db"))
    with memory._connect() as conn:
        with pytest.raises(ValueError, match="non-whitelisted"):
            memory._ensure_column(conn, "tasks; DROP TABLE tasks;--", "note", "TEXT")
        with pytest.raises(ValueError, match="non-whitelisted"):
            memory._ensure_column(conn, "long_term_memories", "subject", "TEXT); DROP TABLE tasks;--")


def test_list_tasks_treats_injection_payload_as_literal(tmp_path):
    memory = AgentTaskMemory(db_path=str(tmp_path / "tasks.db"))
    memory.create_task("safe task", session_id="sess-1")
    rows = memory.list_tasks(session_id="sess-1' OR '1'='1")
    assert rows == []
    rows = memory.list_tasks(session_id="sess-1")
    assert len(rows) == 1
    assert rows[0]["task"] == "safe task"
