"""Тесты для реестра экспериментов (aiengine.core.experiments)."""
import importlib


def _fresh_module(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    import aiengine.core.experiments as experiments

    importlib.reload(experiments)
    return experiments


def test_add_list_delete_experiment(tmp_path, monkeypatch):
    experiments = _fresh_module(tmp_path, monkeypatch)

    assert experiments.list_experiments() == []

    exp = experiments.Experiment(
        id=experiments.new_experiment_id(),
        name="test-model",
        architecture="resnet18",
        dataset_dir="/some/dataset",
        class_names=["cat", "dog"],
        epochs=3,
        final_val_acc=0.87,
        checkpoint_path=experiments.new_checkpoint_path("test-model"),
    )
    experiments.add_experiment(exp)

    items = experiments.list_experiments()
    assert len(items) == 1
    assert items[0].name == "test-model"
    assert items[0].class_names == ["cat", "dog"]

    experiments.delete_experiment(exp.id)
    assert experiments.list_experiments() == []


def test_new_checkpoint_path_is_unique(tmp_path, monkeypatch):
    experiments = _fresh_module(tmp_path, monkeypatch)

    path1 = experiments.new_checkpoint_path("my model")
    path2 = experiments.new_checkpoint_path("my model")
    assert path1 != path2
    assert path1.endswith(".pt")
