"""Вкладка тестирования обученной модели классификации."""
from __future__ import annotations

from pathlib import Path

from PyQt6.QtWidgets import (
    QComboBox,
    QFileDialog,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from aiengine.core import experiments as exp_store
from aiengine.core.classifier import get_device, load_checkpoint, predict_image
from aiengine.ui.widgets import ImagePreview


class TestTab(QWidget):
    def __init__(self):
        super().__init__()
        self.model = None
        self.class_names: list[str] = []
        self._build_ui()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)

        model_box = QGroupBox("Модель")
        model_layout = QHBoxLayout(model_box)
        self.model_combo = QComboBox()
        refresh_btn = QPushButton("Обновить список")
        refresh_btn.clicked.connect(self.refresh_experiments)
        load_btn = QPushButton("Загрузить модель")
        load_btn.clicked.connect(self._load_selected_model)
        model_layout.addWidget(self.model_combo, stretch=1)
        model_layout.addWidget(refresh_btn)
        model_layout.addWidget(load_btn)
        root.addWidget(model_box)

        self.status_label = QLabel("Модель не загружена")
        root.addWidget(self.status_label)

        actions = QHBoxLayout()
        single_btn = QPushButton("Проверить одно изображение...")
        single_btn.clicked.connect(self._predict_single)
        folder_btn = QPushButton("Проверить папку с изображениями...")
        folder_btn.clicked.connect(self._predict_folder)
        actions.addWidget(single_btn)
        actions.addWidget(folder_btn)
        root.addLayout(actions)

        content = QHBoxLayout()

        preview_box = QGroupBox("Изображение")
        preview_layout = QVBoxLayout(preview_box)
        self.preview = ImagePreview()
        preview_layout.addWidget(self.preview)
        self.prediction_label = QLabel("")
        preview_layout.addWidget(self.prediction_label)
        content.addWidget(preview_box)

        results_box = QGroupBox("Результаты")
        results_layout = QVBoxLayout(results_box)
        self.results_table = QTableWidget(0, 2)
        self.results_table.setHorizontalHeaderLabels(["Файл / класс", "Результат"])
        self.results_table.horizontalHeader().setStretchLastSection(True)
        results_layout.addWidget(self.results_table)
        content.addWidget(results_box, stretch=1)

        root.addLayout(content)

        self.progress_bar = QProgressBar()
        root.addWidget(self.progress_bar)

        self.refresh_experiments()

    def refresh_experiments(self) -> None:
        self.model_combo.clear()
        for exp in exp_store.list_experiments():
            label = f"{exp.name} ({exp.architecture}, acc={exp.final_val_acc:.2f})"
            self.model_combo.addItem(label, userData=exp)

    def load_experiment_by_id(self, experiment_id: str) -> None:
        for i in range(self.model_combo.count()):
            exp = self.model_combo.itemData(i)
            if exp and exp.id == experiment_id:
                self.model_combo.setCurrentIndex(i)
                self._load_selected_model()
                return

    def _load_selected_model(self) -> None:
        exp = self.model_combo.currentData()
        if exp is None:
            QMessageBox.warning(self, "Ошибка", "Нет сохранённых моделей. Обучите модель на вкладке 'Обучение'.")
            return
        try:
            self.model, self.class_names, architecture = load_checkpoint(exp.checkpoint_path)
            self.status_label.setText(
                f"Загружена модель '{exp.name}' ({architecture}), классы: {', '.join(self.class_names)}"
            )
        except Exception as exc:  # noqa: BLE001
            QMessageBox.critical(self, "Ошибка загрузки", str(exc))

    def _ensure_model_loaded(self) -> bool:
        if self.model is None:
            QMessageBox.warning(self, "Ошибка", "Сначала загрузите модель.")
            return False
        return True

    def _predict_single(self) -> None:
        if not self._ensure_model_loaded():
            return
        path, _ = QFileDialog.getOpenFileName(self, "Выберите изображение", "", "Images (*.png *.jpg *.jpeg *.bmp)")
        if not path:
            return

        self.preview.set_image_path(path)
        label, prob, ranked = predict_image(self.model, path, self.class_names, get_device())
        self.prediction_label.setText(f"Предсказание: {label} ({prob * 100:.1f}%)")

        self.results_table.setRowCount(0)
        for cls, p in ranked:
            row = self.results_table.rowCount()
            self.results_table.insertRow(row)
            self.results_table.setItem(row, 0, QTableWidgetItem(cls))
            self.results_table.setItem(row, 1, QTableWidgetItem(f"{p * 100:.2f}%"))

    def _predict_folder(self) -> None:
        if not self._ensure_model_loaded():
            return
        folder = QFileDialog.getExistingDirectory(self, "Выберите папку с изображениями")
        if not folder:
            return

        image_paths = [
            p for p in Path(folder).rglob("*") if p.suffix.lower() in (".png", ".jpg", ".jpeg", ".bmp")
        ]
        if not image_paths:
            QMessageBox.information(self, "Пусто", "В папке не найдено изображений.")
            return

        device = get_device()
        self.progress_bar.setRange(0, len(image_paths))
        self.results_table.setRowCount(0)

        correct = 0
        has_labels = False
        for i, img_path in enumerate(image_paths, start=1):
            label, prob, _ = predict_image(self.model, str(img_path), self.class_names, device)

            true_label = img_path.parent.name
            match_note = ""
            if true_label in self.class_names:
                has_labels = True
                if true_label == label:
                    correct += 1
                    match_note = " ✔"
                else:
                    match_note = f" ✘ (истина: {true_label})"

            row = self.results_table.rowCount()
            self.results_table.insertRow(row)
            self.results_table.setItem(row, 0, QTableWidgetItem(str(img_path.relative_to(folder))))
            self.results_table.setItem(row, 1, QTableWidgetItem(f"{label} ({prob * 100:.1f}%){match_note}"))
            self.progress_bar.setValue(i)

        if has_labels:
            accuracy = correct / len(image_paths)
            self.prediction_label.setText(f"Точность на папке: {accuracy * 100:.1f}% ({correct}/{len(image_paths)})")
        else:
            self.prediction_label.setText(f"Обработано изображений: {len(image_paths)}")
