"""Вкладка обучения классификатора изображений."""
from __future__ import annotations

from pathlib import Path

from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QSpinBox,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from aiengine.core import experiments as exp_store
from aiengine.core.classifier import ARCHITECTURES, TrainConfig, save_checkpoint
from aiengine.ui.widgets import TrainingChart
from aiengine.ui.workers import TrainWorker


class TrainTab(QWidget):
    def __init__(self, on_experiment_saved=None):
        super().__init__()
        self.on_experiment_saved = on_experiment_saved
        self.worker: TrainWorker | None = None
        self._last_result = None
        self._last_config: TrainConfig | None = None

        self._build_ui()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        splitter = QSplitter(Qt.Orientation.Horizontal)
        root.addWidget(splitter)

        left = QWidget()
        left_layout = QVBoxLayout(left)

        dataset_box = QGroupBox("Датасет")
        dataset_layout = QHBoxLayout(dataset_box)
        self.dataset_path_edit = QLineEdit()
        self.dataset_path_edit.setPlaceholderText(
            "Папка с подпапками-классами: dataset/кошки/*.jpg, dataset/собаки/*.jpg ..."
        )
        browse_btn = QPushButton("Обзор...")
        browse_btn.clicked.connect(self._browse_dataset)
        dataset_layout.addWidget(self.dataset_path_edit)
        dataset_layout.addWidget(browse_btn)
        left_layout.addWidget(dataset_box)

        params_box = QGroupBox("Параметры обучения")
        form = QFormLayout(params_box)

        self.arch_combo = QComboBox()
        self.arch_combo.addItems(sorted(ARCHITECTURES.keys()))
        form.addRow("Архитектура", self.arch_combo)

        self.epochs_spin = QSpinBox()
        self.epochs_spin.setRange(1, 200)
        self.epochs_spin.setValue(5)
        form.addRow("Эпохи", self.epochs_spin)

        self.batch_spin = QSpinBox()
        self.batch_spin.setRange(1, 256)
        self.batch_spin.setValue(16)
        form.addRow("Batch size", self.batch_spin)

        self.lr_spin = QDoubleSpinBox()
        self.lr_spin.setDecimals(5)
        self.lr_spin.setRange(0.00001, 1.0)
        self.lr_spin.setSingleStep(0.0001)
        self.lr_spin.setValue(0.001)
        form.addRow("Learning rate", self.lr_spin)

        self.val_split_spin = QDoubleSpinBox()
        self.val_split_spin.setRange(0.0, 0.9)
        self.val_split_spin.setSingleStep(0.05)
        self.val_split_spin.setValue(0.2)
        form.addRow("Доля валидации", self.val_split_spin)

        self.name_edit = QLineEdit()
        self.name_edit.setPlaceholderText("Название эксперимента (для истории)")
        form.addRow("Название", self.name_edit)

        left_layout.addWidget(params_box)

        controls = QHBoxLayout()
        self.start_btn = QPushButton("Начать обучение")
        self.start_btn.clicked.connect(self._start_training)
        self.stop_btn = QPushButton("Остановить")
        self.stop_btn.setEnabled(False)
        self.stop_btn.clicked.connect(self._stop_training)
        self.save_btn = QPushButton("Сохранить модель")
        self.save_btn.setEnabled(False)
        self.save_btn.clicked.connect(self._save_model)
        controls.addWidget(self.start_btn)
        controls.addWidget(self.stop_btn)
        controls.addWidget(self.save_btn)
        left_layout.addLayout(controls)

        self.progress_bar = QProgressBar()
        left_layout.addWidget(self.progress_bar)

        self.log_view = QPlainTextEdit()
        self.log_view.setReadOnly(True)
        left_layout.addWidget(self.log_view)

        left_layout.addStretch()
        splitter.addWidget(left)

        right = QWidget()
        right_layout = QVBoxLayout(right)
        right_layout.addWidget(QLabel("Прогресс обучения"))
        self.chart = TrainingChart()
        right_layout.addWidget(self.chart)
        splitter.addWidget(right)

        splitter.setSizes([420, 480])

    def _browse_dataset(self) -> None:
        path = QFileDialog.getExistingDirectory(self, "Выберите папку с датасетом")
        if path:
            self.dataset_path_edit.setText(path)

    def _start_training(self) -> None:
        dataset_dir = self.dataset_path_edit.text().strip()
        if not dataset_dir or not Path(dataset_dir).is_dir():
            QMessageBox.warning(self, "Ошибка", "Укажите существующую папку с датасетом.")
            return

        subdirs = [p for p in Path(dataset_dir).iterdir() if p.is_dir()]
        if len(subdirs) < 2:
            QMessageBox.warning(
                self,
                "Ошибка",
                "Датасет должен содержать минимум 2 подпапки-класса с изображениями.",
            )
            return

        config = TrainConfig(
            dataset_dir=dataset_dir,
            architecture=self.arch_combo.currentText(),
            epochs=self.epochs_spin.value(),
            batch_size=self.batch_spin.value(),
            learning_rate=self.lr_spin.value(),
            val_split=self.val_split_spin.value(),
        )
        self._last_config = config

        self.chart.reset()
        self.log_view.clear()
        self.progress_bar.setRange(0, config.epochs)
        self.progress_bar.setValue(0)
        self.save_btn.setEnabled(False)

        self.worker = TrainWorker(config)
        self.worker.epoch_finished.connect(self._on_epoch_finished)
        self.worker.finished_ok.connect(self._on_finished)
        self.worker.failed.connect(self._on_failed)
        self.worker.start()

        self.start_btn.setEnabled(False)
        self.stop_btn.setEnabled(True)

    def _stop_training(self) -> None:
        if self.worker:
            self.worker.request_stop()
            self.log_view.appendPlainText("Остановка запрошена, дожидаемся конца текущей эпохи...")

    def _on_epoch_finished(self, result) -> None:
        self.chart.add_point(result.epoch, result.train_loss, result.val_loss, result.train_acc, result.val_acc)
        self.progress_bar.setValue(result.epoch)
        self.log_view.appendPlainText(
            f"Эпоха {result.epoch}: train_loss={result.train_loss:.4f} "
            f"train_acc={result.train_acc:.3f} val_loss={result.val_loss:.4f} val_acc={result.val_acc:.3f}"
        )

    def _on_finished(self, result) -> None:
        self._last_result = result
        self.log_view.appendPlainText(f"Обучение завершено. Итоговая val_acc={result.final_val_acc:.3f}")
        self.start_btn.setEnabled(True)
        self.stop_btn.setEnabled(False)
        self.save_btn.setEnabled(True)

    def _on_failed(self, message: str) -> None:
        QMessageBox.critical(self, "Ошибка обучения", message)
        self.start_btn.setEnabled(True)
        self.stop_btn.setEnabled(False)

    def _save_model(self) -> None:
        if not self._last_result or not self._last_config:
            return

        name = self.name_edit.text().strip() or f"{self._last_config.architecture}_model"
        checkpoint_path = exp_store.new_checkpoint_path(name)
        save_checkpoint(
            checkpoint_path,
            self._last_result.model,
            self._last_result.class_names,
            self._last_result.architecture,
        )

        experiment = exp_store.Experiment(
            id=exp_store.new_experiment_id(),
            name=name,
            architecture=self._last_result.architecture,
            dataset_dir=self._last_config.dataset_dir,
            class_names=self._last_result.class_names,
            epochs=len(self._last_result.history),
            final_val_acc=self._last_result.final_val_acc,
            checkpoint_path=checkpoint_path,
        )
        exp_store.add_experiment(experiment)

        QMessageBox.information(self, "Сохранено", f"Модель сохранена: {checkpoint_path}")
        if self.on_experiment_saved:
            self.on_experiment_saved()
