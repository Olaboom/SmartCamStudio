"""System tray integration with programmatic vector camera icon."""
from __future__ import annotations

from PySide6.QtCore import QObject, Qt, Signal
from PySide6.QtGui import QAction, QColor, QIcon, QPainter, QPixmap
from PySide6.QtWidgets import QMenu, QSystemTrayIcon


def create_camera_icon() -> QIcon:
    pix = QPixmap(64, 64)
    pix.fill(Qt.GlobalColor.transparent)
    p = QPainter(pix)
    p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(QColor("#2563EB"))
    p.drawRoundedRect(6, 10, 52, 44, 12, 12)
    p.setBrush(QColor("#F8FAFC"))
    p.drawEllipse(20, 20, 24, 24)
    p.setBrush(QColor("#0F172A"))
    p.drawEllipse(25, 25, 14, 14)
    p.setBrush(QColor("#10B981"))
    p.drawEllipse(45, 16, 7, 7)
    p.end()
    return QIcon(pix)


class SystemTrayController(QObject):
    show_requested = Signal()
    toggle_vcam_requested = Signal()
    toggle_autoframe_requested = Signal()
    check_update_requested = Signal()
    quit_requested = Signal()

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.icon = create_camera_icon()
        self.tray = QSystemTrayIcon(self.icon, parent)
        self.tray.setToolTip("SmartCam Studio — 智能虚拟摄像头")

        menu = QMenu()
        act_show = QAction("打开主控制台", menu)
        act_show.triggered.connect(self.show_requested.emit)
        menu.addAction(act_show)

        act_vcam = QAction("切换虚拟摄像头开关", menu)
        act_vcam.triggered.connect(self.toggle_vcam_requested.emit)
        menu.addAction(act_vcam)

        act_af = QAction("切换定格跟焦开关", menu)
        act_af.triggered.connect(self.toggle_autoframe_requested.emit)
        menu.addAction(act_af)

        act_upd = QAction("检查软件更新...", menu)
        act_upd.triggered.connect(self.check_update_requested.emit)
        menu.addAction(act_upd)

        menu.addSeparator()
        act_quit = QAction("彻底退出", menu)
        act_quit.triggered.connect(self.quit_requested.emit)
        menu.addAction(act_quit)

        self.tray.setContextMenu(menu)
        self.tray.activated.connect(self._on_activated)
        self.tray.show()

    def _on_activated(self, reason: QSystemTrayIcon.ActivationReason) -> None:
        if reason in (
            QSystemTrayIcon.ActivationReason.Trigger,
            QSystemTrayIcon.ActivationReason.DoubleClick,
        ):
            self.show_requested.emit()
