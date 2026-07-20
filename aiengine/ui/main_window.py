"""Главное окно приложения."""
from __future__ import annotations

from PyQt6.QtWidgets import QMainWindow, QTabWidget

from aiengine.core import experiments as exp_store
from aiengine.ui.generate_tab import GenerateTab
from aiengine.ui.history_tab import HistoryTab
from aiengine.ui.test_tab import TestTab
from aiengine.ui.train_tab import TrainTab


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("AIEngineGUI — обучение и тест ИИ для изображений")
        self.resize(1100, 750)

        exp_store.ensure_dirs()

        self.tabs = QTabWidget()
        self.setCentralWidget(self.tabs)

        self.test_tab = TestTab()
        self.train_tab = TrainTab(on_experiment_saved=self._on_experiment_saved)
        self.history_tab = HistoryTab(on_load_to_test=self._load_experiment_into_test)
        self.generate_tab = GenerateTab()

        self.tabs.addTab(self.train_tab, "Обучение")
        self.tabs.addTab(self.test_tab, "Тест")
        self.tabs.addTab(self.generate_tab, "Генерация")
        self.tabs.addTab(self.history_tab, "История")

    def _on_experiment_saved(self) -> None:
        self.test_tab.refresh_experiments()
        self.history_tab.refresh()

    def _load_experiment_into_test(self, experiment_id: str) -> None:
        self.test_tab.refresh_experiments()
        self.test_tab.load_experiment_by_id(experiment_id)
        self.tabs.setCurrentWidget(self.test_tab)
