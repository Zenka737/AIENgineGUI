"""Вкладка генерации изображений диффузионными моделями."""
from __future__ import annotations

import time

from PyQt6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from aiengine.core import experiments as exp_store
from aiengine.core.generator import DEFAULT_MODELS, GenerateConfig, ImageGenerator
from aiengine.ui.widgets import ImagePreview
from aiengine.ui.workers import GenerateWorker


class GenerateTab(QWidget):
    def __init__(self):
        super().__init__()
        self.generator = ImageGenerator()
        self.worker: GenerateWorker | None = None
        self._last_image = None
        self._build_ui()

    def _build_ui(self) -> None:
        root = QHBoxLayout(self)

        left = QWidget()
        left_layout = QVBoxLayout(left)

        model_box = QGroupBox("Модель генерации")
        model_layout = QVBoxLayout(model_box)
        self.model_combo = QComboBox()
        self.model_combo.setEditable(True)
        self.model_combo.addItems(DEFAULT_MODELS)
        model_layout.addWidget(self.model_combo)
        left_layout.addWidget(model_box)

        prompt_box = QGroupBox("Промпт")
        prompt_layout = QVBoxLayout(prompt_box)
        self.prompt_edit = QPlainTextEdit()
        self.prompt_edit.setPlaceholderText("Опишите картинку, например: рыжий кот в очках, digital art")
        self.prompt_edit.setFixedHeight(80)
        prompt_layout.addWidget(self.prompt_edit)

        self.negative_edit = QPlainTextEdit()
        self.negative_edit.setPlaceholderText("Негативный промпт (необязательно)")
        self.negative_edit.setFixedHeight(50)
        prompt_layout.addWidget(self.negative_edit)
        left_layout.addWidget(prompt_box)

        params_box = QGroupBox("Параметры")
        form = QFormLayout(params_box)

        self.steps_spin = QSpinBox()
        self.steps_spin.setRange(1, 100)
        self.steps_spin.setValue(4)
        form.addRow("Шаги (steps)", self.steps_spin)

        self.guidance_spin = QDoubleSpinBox()
        self.guidance_spin.setRange(0.0, 20.0)
        self.guidance_spin.setSingleStep(0.5)
        self.guidance_spin.setValue(0.0)
        form.addRow("Guidance scale", self.guidance_spin)

        self.width_spin = QSpinBox()
        self.width_spin.setRange(128, 1024)
        self.width_spin.setSingleStep(64)
        self.width_spin.setValue(512)
        form.addRow("Ширина", self.width_spin)

        self.height_spin = QSpinBox()
        self.height_spin.setRange(128, 1024)
        self.height_spin.setSingleStep(64)
        self.height_spin.setValue(512)
        form.addRow("Высота", self.height_spin)

        self.seed_checkbox = QCheckBox("Фиксировать seed")
        self.seed_spin = QSpinBox()
        self.seed_spin.setRange(0, 2_147_483_647)
        seed_row = QHBoxLayout()
        seed_row.addWidget(self.seed_checkbox)
        seed_row.addWidget(self.seed_spin)
        form.addRow("Seed", seed_row)

        left_layout.addWidget(params_box)

        self.generate_btn = QPushButton("Сгенерировать")
        self.generate_btn.clicked.connect(self._start_generation)
        left_layout.addWidget(self.generate_btn)

        self.status_label = QLabel(
            "Модель будет скачана с Hugging Face при первом запуске (нужен доступ в интернет)."
        )
        self.status_label.setWordWrap(True)
        left_layout.addWidget(self.status_label)

        self.save_btn = QPushButton("Сохранить изображение...")
        self.save_btn.setEnabled(False)
        self.save_btn.clicked.connect(self._save_image)
        left_layout.addWidget(self.save_btn)

        left_layout.addStretch()
        root.addWidget(left, stretch=1)

        right = QVBoxLayout()
        right.addWidget(QLabel("Результат"))
        self.preview = ImagePreview(size=400)
        right.addWidget(self.preview)
        right.addStretch()
        root.addLayout(right)

    def _start_generation(self) -> None:
        prompt = self.prompt_edit.toPlainText().strip()
        if not prompt:
            QMessageBox.warning(self, "Ошибка", "Введите текстовый промпт.")
            return

        config = GenerateConfig(
            model_id=self.model_combo.currentText().strip(),
            prompt=prompt,
            negative_prompt=self.negative_edit.toPlainText().strip(),
            steps=self.steps_spin.value(),
            guidance_scale=self.guidance_spin.value(),
            width=self.width_spin.value(),
            height=self.height_spin.value(),
            seed=self.seed_spin.value() if self.seed_checkbox.isChecked() else None,
        )

        self.generate_btn.setEnabled(False)
        self.save_btn.setEnabled(False)
        self.status_label.setText("Генерация... (первая загрузка модели может занять несколько минут)")

        self.worker = GenerateWorker(self.generator, config)
        self.worker.finished_ok.connect(self._on_finished)
        self.worker.failed.connect(self._on_failed)
        self.worker.start()

    def _on_finished(self, image) -> None:
        self._last_image = image
        self.preview.set_pil_image(image)
        self.status_label.setText("Готово.")
        self.generate_btn.setEnabled(True)
        self.save_btn.setEnabled(True)

    def _on_failed(self, message: str) -> None:
        QMessageBox.critical(self, "Ошибка генерации", message)
        self.status_label.setText("Ошибка генерации.")
        self.generate_btn.setEnabled(True)

    def _save_image(self) -> None:
        if self._last_image is None:
            return
        default_path = str(exp_store.GENERATED_DIR / f"generated_{int(time.time())}.png")
        path, _ = QFileDialog.getSaveFileName(self, "Сохранить изображение", default_path, "PNG (*.png)")
        if path:
            ImageGenerator.save_image(self._last_image, path)
