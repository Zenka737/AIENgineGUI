"""Тесты для aiengine.core.classifier, не требующие загрузки предобученных весов."""
from aiengine.core.classifier import ARCHITECTURES, build_model


def test_architectures_registry_not_empty():
    assert set(ARCHITECTURES.keys()) == {
        "resnet18",
        "resnet34",
        "mobilenet_v3_small",
        "efficientnet_b0",
    }


def test_build_model_sets_output_classes():
    model = build_model("resnet18", num_classes=5, pretrained=False)
    assert model.fc.out_features == 5


def test_build_model_unknown_architecture_raises():
    try:
        build_model("does_not_exist", num_classes=2, pretrained=False)
    except ValueError:
        pass
    else:
        raise AssertionError("Expected ValueError for unknown architecture")
