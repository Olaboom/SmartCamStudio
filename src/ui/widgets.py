"""Bespoke studio-grade Qt6 widgets: ToggleSwitch, LabeledSlider, SegmentedBar, BackdropTile."""
from __future__ import annotations

from pathlib import Path
from PySide6.QtCore import Property, QEasingCurve, QPropertyAnimation, QRectF, QSize, Qt, Signal
from PySide6.QtGui import QColor, QFont, QImage, QLinearGradient, QPainter, QPainterPath, QPen, QPixmap
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSizePolicy,
    QSlider,
    QVBoxLayout,
    QWidget,
)


class ToggleSwitch(QWidget):
    """Tactile pill toggle switch replacing standard checkboxes."""

    toggled = Signal(bool)

    def __init__(self, checked: bool = False, accent: str = "#F59E0B", parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setFixedSize(44, 24)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self._checked = checked
        self._accent = QColor(accent)
        self._knob_pos = 1.0 if checked else 0.0

        self._anim = QPropertyAnimation(self, b"knobPos", self)
        self._anim.setDuration(160)
        self._anim.setEasingCurve(QEasingCurve.Type.OutCubic)

    def get_knob_pos(self) -> float:
        return self._knob_pos

    def set_knob_pos(self, val: float) -> None:
        self._knob_pos = val
        self.update()

    knobPos = Property(float, get_knob_pos, set_knob_pos)

    def isChecked(self) -> bool:
        return self._checked

    def setChecked(self, checked: bool) -> None:
        if self._checked == checked:
            return
        self._checked = checked
        self._anim.stop()
        self._anim.setStartValue(self._knob_pos)
        self._anim.setEndValue(1.0 if checked else 0.0)
        self._anim.start()
        self.update()

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self.setChecked(not self._checked)
            self.toggled.emit(self._checked)

    def paintEvent(self, _event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        rect = QRectF(1, 1, self.width() - 2, self.height() - 2)

        off_col = QColor("#272B35")
        r = int(off_col.red() + (self._accent.red() - off_col.red()) * self._knob_pos)
        g = int(off_col.green() + (self._accent.green() - off_col.green()) * self._knob_pos)
        b = int(off_col.blue() + (self._accent.blue() - off_col.blue()) * self._knob_pos)

        p.setPen(QPen(QColor("#363B47"), 1.0))
        p.setBrush(QColor(r, g, b))
        p.drawRoundedRect(rect, 11, 11)

        kx = 3.0 + self._knob_pos * (self.width() - 24.0)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor("#FFFFFF"))
        p.drawEllipse(QRectF(kx, 3.0, 18.0, 18.0))


class SwitchRow(QWidget):
    """Clean horizontal row with title, optional subtitle, and right-aligned ToggleSwitch."""

    toggled = Signal(bool)

    def __init__(
        self,
        title: str,
        subtitle: str = "",
        checked: bool = False,
        accent: str = "#F59E0B",
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 2, 0, 2)
        lay.setSpacing(12)

        text_col = QVBoxLayout()
        text_col.setContentsMargins(0, 0, 0, 0)
        text_col.setSpacing(2)
        lbl_t = QLabel(title)
        lbl_t.setStyleSheet("color:#F3F4F6; font-size:13px; font-weight:600; background:transparent;")
        text_col.addWidget(lbl_t)
        if subtitle:
            lbl_s = QLabel(subtitle)
            lbl_s.setWordWrap(True)
            lbl_s.setStyleSheet("color:#8B93A4; font-size:11.5px; background:transparent;")
            text_col.addWidget(lbl_s)

        lay.addLayout(text_col, stretch=1)
        self.switch = ToggleSwitch(checked=checked, accent=accent)
        self.switch.toggled.connect(self.toggled.emit)
        lay.addWidget(self.switch, alignment=Qt.AlignmentFlag.AlignVCenter)

    def setChecked(self, checked: bool) -> None:
        self.switch.setChecked(checked)


class ResettableSlider(QSlider):
    """Horizontal slider that resets to its default value on double-click."""

    def __init__(self, default_value: int, parent: QWidget | None = None) -> None:
        super().__init__(Qt.Orientation.Horizontal, parent)
        self.default_value = default_value
        self.setCursor(Qt.CursorShape.PointingHandCursor)

    def mouseDoubleClickEvent(self, _event) -> None:
        self.setValue(self.default_value)


class LabeledSlider(QWidget):
    """Precision studio fader with tabular readout and double-click-to-reset."""

    valueChanged = Signal(int)

    def __init__(
        self,
        title: str,
        min_v: int,
        max_v: int,
        cur_v: int,
        default_v: int,
        fmt_fn=None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._fmt_fn = fmt_fn or (lambda v: str(v))
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 2, 0, 4)
        lay.setSpacing(5)

        top = QHBoxLayout()
        top.setContentsMargins(0, 0, 0, 0)
        self.lbl_title = QLabel(title)
        self.lbl_title.setStyleSheet("color:#D1D5DB; font-size:12.5px; font-weight:500; background:transparent;")
        self.lbl_val = QLabel(self._fmt_fn(cur_v))
        self.lbl_val.setStyleSheet(
            "color:#F59E0B; font-family:'Consolas','Segoe UI'; font-size:12.5px; font-weight:700; background:transparent;"
        )
        top.addWidget(self.lbl_title)
        top.addStretch(1)
        top.addWidget(self.lbl_val)
        lay.addLayout(top)

        self.slider = ResettableSlider(default_value=default_v)
        self.slider.setRange(min_v, max_v)
        self.slider.setValue(cur_v)
        self.slider.setToolTip("双击滑块恢复默认值")
        self.slider.valueChanged.connect(self._on_val)
        lay.addWidget(self.slider)

    def _on_val(self, v: int) -> None:
        self.lbl_val.setText(self._fmt_fn(v))
        self.valueChanged.emit(v)

    def setValue(self, v: int) -> None:
        self.slider.setValue(v)


class SegmentedBar(QFrame):
    """Clean pill-segmented selector bar."""

    changed = Signal(str)

    def __init__(self, items: list[tuple[str, str]], active_key: str, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("SegmentedContainer")
        lay = QHBoxLayout(self)
        lay.setContentsMargins(4, 4, 4, 4)
        lay.setSpacing(4)
        self._btns: dict[str, QPushButton] = {}

        for key, label in items:
            b = QPushButton(label)
            b.setObjectName("SegBtn")
            b.setCheckable(True)
            b.setCursor(Qt.CursorShape.PointingHandCursor)
            b.setChecked(key == active_key)
            b.clicked.connect(lambda _c, k=key: self._select(k))
            self._btns[key] = b
            lay.addWidget(b, stretch=1)

    def _select(self, key: str) -> None:
        self.set_active(key)
        self.changed.emit(key)

    def set_active(self, key: str) -> None:
        for k, btn in self._btns.items():
            btn.blockSignals(True)
            btn.setChecked(k == key)
            btn.blockSignals(False)


class BackdropTile(QWidget):
    """Visual swatch card for background presets & custom images."""

    clicked = Signal()

    def __init__(
        self,
        title: str,
        image_path: str | None = None,
        gradient_colors: tuple[str, str] | None = None,
        selected: bool = False,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.title = title
        self.selected = selected
        self.setFixedSize(112, 68)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self._pix: QPixmap | None = None
        self._grad = gradient_colors

        if image_path and Path(image_path).exists():
            img = QImage(image_path)
            if not img.isNull():
                self._pix = QPixmap.fromImage(
                    img.scaled(112, 68, Qt.AspectRatioMode.KeepAspectRatioByExpanding, Qt.TransformationMode.SmoothTransformation)
                )

    def set_selected(self, sel: bool) -> None:
        self.selected = sel
        self.update()

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self.clicked.emit()

    def paintEvent(self, _event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)

        rect = QRectF(2, 2, self.width() - 4, self.height() - 4)
        path = QPainterPath()
        path.addRoundedRect(rect, 9, 9)
        p.setClipPath(path)

        if self._pix is not None:
            p.drawPixmap(rect.toRect(), self._pix)
        elif self._grad is not None:
            grad = QLinearGradient(rect.topLeft(), rect.bottomRight())
            grad.setColorAt(0.0, QColor(self._grad[0]))
            grad.setColorAt(1.0, QColor(self._grad[1]))
            p.fillPath(path, grad)
        else:
            p.fillPath(path, QColor("#20242C"))

        # Bottom label scrim
        scrim = QRectF(rect.x(), rect.bottom() - 22, rect.width(), 22)
        p.fillRect(scrim, QColor(10, 12, 16, 185))
        p.setPen(QColor("#F3F4F6"))
        f = QFont("Microsoft YaHei UI", 8)
        f.setBold(True)
        p.setFont(f)
        p.drawText(scrim, Qt.AlignmentFlag.AlignCenter, self.title)

        p.setClipping(False)
        border_col = QColor("#F59E0B") if self.selected else QColor("#2E3440")
        border_w = 2.2 if self.selected else 1.0
        p.setPen(QPen(border_col, border_w))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawRoundedRect(rect, 9, 9)

    def sizeHint(self) -> QSize:
        return QSize(112, 68)
