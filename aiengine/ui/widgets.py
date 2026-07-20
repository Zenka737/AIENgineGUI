"""Общие переиспользуемые виджеты."""
from __future__ import annotations

from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from PyQt6.QtCore import Qt
from PyQt6.QtGui import QPixmap
from PyQt6.QtWidgets import QLabel


class TrainingChart(FigureCanvasQTAgg):
    """Живой график loss/accuracy по эпохам."""

    def __init__(self):
        self.figure = Figure(figsize=(5, 3))
        super().__init__(self.figure)
        self.ax_loss = self.figure.add_subplot(121)
        self.ax_acc = self.figure.add_subplot(122)
        self.reset()

    def reset(self) -> None:
        self.epochs: list[int] = []
        self.train_loss: list[float] = []
        self.val_loss: list[float] = []
        self.train_acc: list[float] = []
        self.val_acc: list[float] = []
        self._redraw()

    def add_point(self, epoch: int, train_loss: float, val_loss: float, train_acc: float, val_acc: float) -> None:
        self.epochs.append(epoch)
        self.train_loss.append(train_loss)
        self.val_loss.append(val_loss)
        self.train_acc.append(train_acc)
        self.val_acc.append(val_acc)
        self._redraw()

    def _redraw(self) -> None:
        self.ax_loss.clear()
        self.ax_acc.clear()

        self.ax_loss.set_title("Loss")
        self.ax_loss.plot(self.epochs, self.train_loss, label="train")
        self.ax_loss.plot(self.epochs, self.val_loss, label="val")
        self.ax_loss.legend(fontsize=7)

        self.ax_acc.set_title("Accuracy")
        self.ax_acc.plot(self.epochs, self.train_acc, label="train")
        self.ax_acc.plot(self.epochs, self.val_acc, label="val")
        self.ax_acc.legend(fontsize=7)

        self.figure.tight_layout()
        self.draw()


class ImagePreview(QLabel):
    """Квадратный превью-виджет для картинок."""

    def __init__(self, size: int = 320):
        super().__init__()
        self._size = size
        self.setFixedSize(size, size)
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setStyleSheet("border: 1px solid #888; background: #222;")
        self.setText("Нет изображения")

    def set_image_path(self, path: str) -> None:
        pixmap = QPixmap(path)
        self._set_pixmap(pixmap)

    def set_pil_image(self, image) -> None:
        from PIL.ImageQt import ImageQt

        qt_image = ImageQt(image.convert("RGB"))
        pixmap = QPixmap.fromImage(qt_image)
        self._set_pixmap(pixmap)

    def _set_pixmap(self, pixmap: QPixmap) -> None:
        if pixmap.isNull():
            self.setText("Не удалось загрузить изображение")
            return
        scaled = pixmap.scaled(
            self._size,
            self._size,
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        self.setPixmap(scaled)
