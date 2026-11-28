"""Session microphone controls and the device settings dialog."""
from __future__ import annotations

import math
import time

from PySide6.QtCore import QTimer, Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QProgressBar,
    QPushButton,
)

from src.audio.bridge import CABLE_URL, AudioSetupError, MicrophoneBridge, list_audio_devices
from src.config import AppConfig
from src.startup import set_startup_enabled, startup_enabled


class MicrophoneBar(QFrame):
    settings_changed = Signal()

    def __init__(self, cfg: AppConfig, parent=None) -> None:
        super().__init__(parent)
        self.cfg = cfg
        self.bridge = MicrophoneBridge()
        self.setObjectName("ControlBar")
        row = QHBoxLayout(self)
        row.setContentsMargins(16, 8, 16, 8)
        row.setSpacing(10)
        self.toggle = QPushButton("开启麦克风")
        self.toggle.clicked.connect(self._toggle_capture)
        row.addWidget(self.toggle)
        self.mute = QPushButton("静音")
        self.mute.setCheckable(True)
        self.mute.toggled.connect(self._toggle_mute)
        self.mute.setEnabled(False)
        row.addWidget(self.mute)
        self.overdrive = QPushButton("炸麦")
        self.overdrive.setObjectName("MicOverdrive")
        self.overdrive.setCheckable(True)
        self.overdrive.setToolTip("炸麦变声")
        self.overdrive.setAccessibleName("炸麦变声")
        self.overdrive.setEnabled(False)
        self.overdrive.toggled.connect(self._toggle_overdrive)
        row.addWidget(self.overdrive)
        self.meter = QProgressBar()
        self.meter.setRange(0, 100)
        self.meter.setValue(0)
        self.meter.setTextVisible(False)
        self.meter.setFixedSize(80, 8)
        self.meter.setAccessibleName("麦克风输出电平")
        self.meter.setStyleSheet(
            "QProgressBar { background: #292e37; border: 0; border-radius: 4px; }"
            "QProgressBar::chunk { background: #10b981; border-radius: 4px; }"
        )
        row.addWidget(self.meter)
        self.status = QLabel("麦克风已关闭")
        self.status.setWordWrap(True)
        self.status.setStyleSheet("color: #aab1bf;")
        row.addWidget(self.status, stretch=1)
        self.settings = QPushButton("设置")
        self.settings.clicked.connect(self.open_settings)
        row.addWidget(self.settings)

        self._timer = QTimer(self)
        self._timer.setInterval(80)
        self._timer.timeout.connect(self._update_meter)

    def _toggle_capture(self) -> None:
        if self._timer.isActive():
            self.stop()
            return
        self.bridge.denoise_enabled = self.cfg.mic_denoise
        try:
            self.bridge.start(self.cfg.mic_input)
        except AudioSetupError as exc:
            self.stop(str(exc))
            return
        except Exception as exc:
            self.stop("麦克风未启动，请检查 Windows 麦克风权限和设备")
            self.status.setToolTip(str(exc))
            return
        self.toggle.setText("关闭麦克风")
        self.mute.setEnabled(True)
        self.overdrive.setEnabled(True)
        self._show_capture_status()
        self._timer.start()

    def _show_capture_status(self) -> None:
        if self.bridge.muted:
            text = "已静音"
        elif self.bridge.overdrive_enabled:
            text = "正在收音 · 炸麦"
        else:
            text = "正在收音 · 降噪开启" if self.bridge.denoise_enabled else "正在收音 · 降噪关闭"
        self.status.setText(text)
        self.status.setToolTip(f"微信输入设备：{self.bridge.receiver}")

    def _toggle_mute(self, muted: bool) -> None:
        self.bridge.muted = muted
        self.mute.setText("取消静音" if muted else "静音")
        if muted:
            self.meter.setValue(0)
        if self._timer.isActive():
            self._show_capture_status()

    def _toggle_overdrive(self, enabled: bool) -> None:
        self.bridge.overdrive_enabled = enabled
        if self._timer.isActive():
            self._show_capture_status()

    def _update_meter(self) -> None:
        if self.bridge.error or not self.bridge.active or time.monotonic() - self.bridge.last_frame > 1.5:
            self.stop(self.bridge.error or "麦克风已断开，请检查设备后重新开启")
            return
        peak = 0 if self.bridge.muted else self.bridge.level
        db = 20 * math.log10(max(peak, 0.001))
        self.meter.setValue(max(0, min(100, round((db + 60) * 100 / 60))))

    def stop(self, message: str = "麦克风已关闭") -> None:
        self._timer.stop()
        self.bridge.stop()
        self.mute.setChecked(False)
        self.mute.setEnabled(False)
        self.overdrive.setChecked(False)
        self.overdrive.setEnabled(False)
        self.toggle.setText("开启麦克风")
        self.meter.setValue(0)
        self.status.setText(message)
        self.status.setToolTip("")

    def open_settings(self) -> None:
        dialog = QDialog(self)
        dialog.setWindowTitle("SmartCam 设置")
        dialog.setMinimumWidth(390)
        dialog.setStyleSheet("QDialog { background: #171a20; } QCheckBox { color: #e5e7eb; }")
        form = QFormLayout(dialog)
        form.setContentsMargins(18, 18, 18, 18)
        form.setVerticalSpacing(12)
        inputs = QComboBox()
        inputs.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        inputs.setMinimumContentsLength(18)
        inputs.addItem("Windows 默认麦克风", "")
        try:
            devices = list_audio_devices()
        except Exception:
            devices = None
        if devices is not None:
            for dev in devices.inputs:
                inputs.addItem(dev.name, dev.name)
        selected = inputs.findData(self.cfg.mic_input)
        if selected < 0 and self.cfg.mic_input:
            inputs.addItem(f"未连接：{self.cfg.mic_input}", self.cfg.mic_input)
            selected = inputs.count() - 1
        inputs.setCurrentIndex(max(selected, 0))
        inputs.setEnabled(not self._timer.isActive() and devices is not None)
        if self._timer.isActive():
            inputs.setToolTip("关闭麦克风后可以切换设备")
        form.addRow("输入设备", inputs)
        denoise = QCheckBox("基础降噪")
        denoise.setChecked(self.cfg.mic_denoise)
        form.addRow(denoise)
        startup = QCheckBox("开机启动（只待机）")
        try:
            current_startup = startup_enabled()
            startup.setChecked(current_startup)
        except OSError:
            current_startup = False
            startup.setEnabled(False)
        form.addRow(startup)
        if devices and devices.sink:
            cable = QLabel(f"微信麦克风：{devices.receiver}")
            cable.setTextFormat(Qt.TextFormat.PlainText)
        elif devices:
            cable = QLabel(f'未检测到 VB-CABLE。<a href="{CABLE_URL}">获取驱动</a>')
            cable.setOpenExternalLinks(True)
        else:
            cable = QLabel("Windows 音频服务不可用")
        cable.setWordWrap(True)
        form.addRow(cable)
        actions = QDialogButtonBox(QDialogButtonBox.StandardButton.Save | QDialogButtonBox.StandardButton.Cancel)
        actions.button(QDialogButtonBox.StandardButton.Save).setText("保存")
        actions.button(QDialogButtonBox.StandardButton.Cancel).setText("取消")
        actions.accepted.connect(dialog.accept)
        actions.rejected.connect(dialog.reject)
        form.addRow(actions)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        if startup.isEnabled() and startup.isChecked() != current_startup:
            try:
                set_startup_enabled(startup.isChecked())
            except OSError:
                QMessageBox.warning(self, "开机启动", "Windows 未能保存开机启动设置。")
        self.cfg.mic_input = inputs.currentData()
        self.cfg.mic_denoise = denoise.isChecked()
        self.bridge.denoise_enabled = self.cfg.mic_denoise
        if self._timer.isActive():
            self._show_capture_status()
        else:
            self.stop()
        self.settings_changed.emit()
