"""Вкладка истории обученных моделей."""
from __future__ import annotations

from PyQt6.QtWidgets import (
    QHBoxLayout,
    QMessageBox,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from aiengine.core import experiments as exp_store


class HistoryTab(QWidget):
    def __init__(self, on_load_to_test=None):
        super().__init__()
        self.on_load_to_test = on_load_to_test
        self._build_ui()
        self.refresh()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)

        self.table = QTableWidget(0, 6)
        self.table.setHorizontalHeaderLabels(
            ["Название", "Архитектура", "Классы", "Эпохи", "Val accuracy", "Датасет"]
        )
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        root.addWidget(self.table)

        actions = QHBoxLayout()
        refresh_btn = QPushButton("Обновить")
        refresh_btn.clicked.connect(self.refresh)
        load_btn = QPushButton("Загрузить в 'Тест'")
        load_btn.clicked.connect(self._load_selected)
        delete_btn = QPushButton("Удалить")
        delete_btn.clicked.connect(self._delete_selected)
        actions.addWidget(refresh_btn)
        actions.addWidget(load_btn)
        actions.addWidget(delete_btn)
        root.addLayout(actions)

    def refresh(self) -> None:
        self._experiments = exp_store.list_experiments()
        self.table.setRowCount(0)
        for exp in self._experiments:
            row = self.table.rowCount()
            self.table.insertRow(row)
            self.table.setItem(row, 0, QTableWidgetItem(exp.name))
            self.table.setItem(row, 1, QTableWidgetItem(exp.architecture))
            self.table.setItem(row, 2, QTableWidgetItem(", ".join(exp.class_names)))
            self.table.setItem(row, 3, QTableWidgetItem(str(exp.epochs)))
            self.table.setItem(row, 4, QTableWidgetItem(f"{exp.final_val_acc * 100:.1f}%"))
            self.table.setItem(row, 5, QTableWidgetItem(exp.dataset_dir))

    def _selected_experiment(self):
        row = self.table.currentRow()
        if row < 0 or row >= len(self._experiments):
            return None
        return self._experiments[row]

    def _load_selected(self) -> None:
        exp = self._selected_experiment()
        if exp is None:
            QMessageBox.warning(self, "Ошибка", "Выберите модель в таблице.")
            return
        if self.on_load_to_test:
            self.on_load_to_test(exp.id)

    def _delete_selected(self) -> None:
        exp = self._selected_experiment()
        if exp is None:
            QMessageBox.warning(self, "Ошибка", "Выберите модель в таблице.")
            return
        confirm = QMessageBox.question(self, "Удалить", f"Удалить модель '{exp.name}'?")
        if confirm == QMessageBox.StandardButton.Yes:
            exp_store.delete_experiment(exp.id)
            self.refresh()
