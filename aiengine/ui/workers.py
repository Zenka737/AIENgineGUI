"""Фоновые потоки, чтобы обучение/генерация не блокировали GUI."""
from __future__ import annotations

from PyQt6.QtCore import QThread, pyqtSignal

from aiengine.core.classifier import EpochResult, TrainConfig, TrainResult, train_model
from aiengine.core.generator import GenerateConfig, ImageGenerator


class TrainWorker(QThread):
    epoch_finished = pyqtSignal(object)  # EpochResult
    finished_ok = pyqtSignal(object)  # TrainResult
    failed = pyqtSignal(str)

    def __init__(self, config: TrainConfig):
        super().__init__()
        self.config = config
        self._stop_requested = False

    def request_stop(self) -> None:
        self._stop_requested = True

    def run(self) -> None:
        try:
            result: TrainResult = train_model(
                self.config,
                on_epoch_end=lambda r: self.epoch_finished.emit(r),
                should_stop=lambda: self._stop_requested,
            )
            self.finished_ok.emit(result)
        except Exception as exc:  # noqa: BLE001
            self.failed.emit(str(exc))


class GenerateWorker(QThread):
    finished_ok = pyqtSignal(object)  # PIL.Image
    failed = pyqtSignal(str)

    def __init__(self, generator: ImageGenerator, config: GenerateConfig):
        super().__init__()
        self.generator = generator
        self.config = config

    def run(self) -> None:
        try:
            image = self.generator.generate(self.config)
            self.finished_ok.emit(image)
        except Exception as exc:  # noqa: BLE001
            self.failed.emit(str(exc))
