"""Dark Optical Studio dialogs for App Auto-Update and Virtual Camera Usage Guide."""
from __future__ import annotations

from pathlib import Path
import webbrowser

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QProgressBar,
    QPushButton,
    QTextBrowser,
    QVBoxLayout,
    QWidget,
)

from src.updater import (
    ReleaseInfo,
    UpdateCheckWorker,
    UpdateDownloadWorker,
    launch_self_upgrade_and_Cleanup,
)
from src.version import APP_VERSION, GITHUB_RELEASES_PAGE

DIALOG_QSS = """
QDialog {
    background-color: #0E1013;
    color: #F3F4F6;
    font-family: 'Segoe UI Variable Display', 'Microsoft YaHei UI', sans-serif;
}
QFrame#Panel {
    background-color: #171A20;
    border: 1px solid #262B36;
    border-radius: 12px;
}
QLabel {
    background: transparent;
    color: #E5E7EB;
}
QTextBrowser {
    background-color: #12151A;
    border: 1px solid #252A34;
    border-radius: 8px;
    color: #D1D5DB;
    padding: 10px;
    font-size: 12.5px;
}
QProgressBar {
    background-color: #1E222A;
    border: 1px solid #2E3441;
    border-radius: 6px;
    height: 14px;
    text-align: center;
    color: #F9FAFB;
    font-size: 11px;
    font-weight: 700;
}
QProgressBar::chunk {
    background-color: #F59E0B;
    border-radius: 5px;
}
QPushButton {
    background-color: #20242D;
    color: #E5E7EB;
    border: 1px solid #2E3441;
    border-radius: 8px;
    padding: 8px 16px;
    font-weight: 600;
}
QPushButton:hover {
    background-color: #2A303C;
}
QPushButton#PrimaryAmber {
    background-color: #D97706;
    border: 1px solid #F59E0B;
    color: #FFFFFF;
}
QPushButton#PrimaryAmber:hover {
    background-color: #F59E0B;
    color: #0E1013;
}
"""


class UsageGuideDialog(QDialog):
    """Step-by-step guide explaining how to select SmartCam Studio in third-party apps."""

    def __init__(self, vcam_active: bool, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("如何在其他软件中调用虚拟摄像头")
        self.setFixedSize(540, 520)
        self.setStyleSheet(DIALOG_QSS)

        lay = QVBoxLayout(self)
        lay.setContentsMargins(22, 20, 22, 20)
        lay.setSpacing(14)

        title = QLabel("在会议 / 聊天 / 直播软件中使用 SmartCam Studio")
        title.setStyleSheet("font-size:16px; font-weight:700; color:#F9FAFB;")
        lay.addWidget(title)

        status_txt = (
            "● 当前状态：虚拟摄像头正在推流（名称：OBS Virtual Camera），可直接选用！"
            if vcam_active
            else "○ 当前状态：虚拟摄像头未开启推流，请先点击主界面右上角按钮开启「ON AIR 推流」！"
        )
        status_col = "#10B981" if vcam_active else "#F59E0B"
        lbl_st = QLabel(status_txt)
        lbl_st.setWordWrap(True)
        lbl_st.setStyleSheet(f"color:{status_col}; font-size:12.5px; font-weight:700;")
        lay.addWidget(lbl_st)

        panel = QFrame()
        panel.setObjectName("Panel")
        p_lay = QVBoxLayout(panel)
        p_lay.setContentsMargins(16, 14, 16, 14)
        p_lay.setSpacing(10)

        steps_html = (
            "<b>第一步：保持本软件开启或最小化在后台</b><br>"
            "点击右上角关闭按钮 <code>×</code> 会自动最小化到右下角系统托盘，持续在后台提供虚拟画面。<br><br>"
            "<b>第二步：在目标软件中将摄像头切换为 <span style='color:#F59E0B;'>OBS Virtual Camera</span></b><br>"
            "• <b>微信 / QQ 视频通话</b>：设置 → 音视频通话 → 摄像头 → 选择 <code>OBS Virtual Camera</code><br>"
            "• <b>腾讯会议 / 飞书 / 钉钉 / Zoom</b>：开启视频箭头 `^` → 视频设置 → 选择 <code>OBS Virtual Camera</code><br>"
            "• <b>Discord / 浏览器 (Chrome / Edge)</b>：语音和视频设置 / 网站相机权限 → 选择 <code>OBS Virtual Camera</code><br><br>"
            "<b>微信未显示摄像头或提示无法打开时</b><br>"
            "先确认 SmartCam 状态为「虚拟摄像头运行中」。首次安装或修复驱动后，"
            "从微信托盘菜单退出，再重新打开微信并选择 <code>OBS Virtual Camera</code>。<br><br>"
            "<span style='color:#9CA3AF;'>提示：千万不要在其他软件里选回 <code>Integrated Camera</code>（那是未经处理的物理原相机），"
            "否则还会跟本软件抢占物理摄像头。</span>"
        )
        lbl_steps = QLabel(steps_html)
        lbl_steps.setWordWrap(True)
        lbl_steps.setTextFormat(Qt.TextFormat.RichText)
        lbl_steps.setStyleSheet("font-size:12.5px; line-height:1.5;")
        p_lay.addWidget(lbl_steps)
        lay.addWidget(panel, stretch=1)

        btn_row = QHBoxLayout()
        btn_row.addStretch(1)
        btn_ok = QPushButton("我知道了")
        btn_ok.setObjectName("PrimaryAmber")
        btn_ok.clicked.connect(self.accept)
        btn_row.addWidget(btn_ok)
        lay.addLayout(btn_row)


class UpdateDialog(QDialog):
    """Checks GitHub Releases, displays changelog, downloads .exe, and triggers hot self-upgrade."""

    upgrade_ready_to_restart = Signal()

    def __init__(self, cached_info: ReleaseInfo | None = None, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("检查软件更新 — SmartCam Studio")
        self.setFixedSize(520, 390)
        self.setStyleSheet(DIALOG_QSS)

        self._info: ReleaseInfo | None = cached_info
        self._check_worker: UpdateCheckWorker | None = None
        self._dl_worker: UpdateDownloadWorker | None = None

        lay = QVBoxLayout(self)
        lay.setContentsMargins(22, 20, 22, 20)
        lay.setSpacing(12)

        hdr = QHBoxLayout()
        lbl_title = QLabel("软件版本更新")
        lbl_title.setStyleSheet("font-size:16px; font-weight:700; color:#F9FAFB;")
        lbl_cur = QLabel(f"当前版本：v{APP_VERSION}")
        lbl_cur.setStyleSheet("color:#9CA3AF; font-family:'Consolas'; font-size:12.5px;")
        hdr.addWidget(lbl_title)
        hdr.addStretch(1)
        hdr.addWidget(lbl_cur)
        lay.addLayout(hdr)

        self.lbl_state = QLabel("正在连接 GitHub 检查最新版本...")
        self.lbl_state.setWordWrap(True)
        self.lbl_state.setStyleSheet("color:#FBBF24; font-size:13px; font-weight:600;")
        lay.addWidget(self.lbl_state)

        self.notes_box = QTextBrowser()
        self.notes_box.setOpenExternalLinks(True)
        lay.addWidget(self.notes_box, stretch=1)

        self.prog_bar = QProgressBar()
        self.prog_bar.setRange(0, 100)
        self.prog_bar.setValue(0)
        self.prog_bar.setVisible(False)
        lay.addWidget(self.prog_bar)

        foot = QHBoxLayout()
        btn_web = QPushButton("打开 GitHub Releases")
        btn_web.clicked.connect(lambda: webbrowser.open(self._info.html_url if self._info else GITHUB_RELEASES_PAGE))
        foot.addWidget(btn_web)
        foot.addStretch(1)

        self.btn_recheck = QPushButton("重新检测")
        self.btn_recheck.clicked.connect(self.start_check)
        foot.addWidget(self.btn_recheck)

        self.btn_action = QPushButton("一键下载并更新")
        self.btn_action.setObjectName("PrimaryAmber")
        self.btn_action.setEnabled(False)
        self.btn_action.clicked.connect(self._start_download)
        foot.addWidget(self.btn_action)

        lay.addLayout(foot)

        if self._info is not None:
            self._render_info(self._info)
        else:
            self.start_check()

    def start_check(self) -> None:
        if self._dl_worker is not None and self._dl_worker.isRunning():
            return
        self.lbl_state.setText("正在连接 GitHub Releases 检查更新...")
        self.lbl_state.setStyleSheet("color:#FBBF24; font-size:13px; font-weight:600;")
        self.btn_recheck.setEnabled(False)
        self.btn_action.setEnabled(False)

        self._check_worker = UpdateCheckWorker()
        self._check_worker.finished_ok.connect(self._on_check_ok)
        self._check_worker.failed.connect(self._on_check_err)
        self._check_worker.start()

    def _on_check_ok(self, info: ReleaseInfo) -> None:
        self._info = info
        self.btn_recheck.setEnabled(True)
        self._render_info(info)

    def _on_check_err(self, err: str) -> None:
        self.btn_recheck.setEnabled(True)
        self.lbl_state.setText("连接 GitHub 失败，请检查网络或点击左下方按钮在浏览器查看。")
        self.lbl_state.setStyleSheet("color:#EF4444; font-size:12.5px; font-weight:600;")
        self.notes_box.setPlainText(f"错误详情：{err}\n\n仓库地址：{GITHUB_RELEASES_PAGE}")

    def _render_info(self, info: ReleaseInfo) -> None:
        size_str = f" ({info.asset_size / 1048576:.1f} MB)" if info.asset_size > 0 else ""
        self.notes_box.setMarkdown(f"### {info.name}\n\n{info.body}")
        if info.has_update:
            self.lbl_state.setText(f"发现新版本 {info.tag_name}{size_str}！点击下方按钮即可全自动下载并重启升级。")
            self.lbl_state.setStyleSheet("color:#10B981; font-size:13px; font-weight:700;")
            self.btn_action.setText(f"立即更新至 {info.tag_name}")
            self.btn_action.setEnabled(bool(info.download_url))
        else:
            self.lbl_state.setText(f"当前已是最新版本 (v{APP_VERSION} / 远端最新：{info.tag_name or '无'})。")
            self.lbl_state.setStyleSheet("color:#10B981; font-size:13px; font-weight:600;")
            if info.download_url:
                self.btn_action.setText("重新下载覆盖安装")
                self.btn_action.setEnabled(True)
            else:
                self.btn_action.setEnabled(False)

    def _start_download(self) -> None:
        if self._info is None:
            return
        self.btn_action.setEnabled(False)
        self.btn_recheck.setEnabled(False)
        self.prog_bar.setValue(0)
        self.prog_bar.setVisible(True)
        self.lbl_state.setText("正在高速下载更新包（保存在 D 盘目录，不占 C 盘）...")
        self.lbl_state.setStyleSheet("color:#F59E0B; font-size:12.5px; font-weight:600;")

        self._dl_worker = UpdateDownloadWorker(self._info)
        self._dl_worker.progress.connect(self._on_dl_progress)
        self._dl_worker.finished_ok.connect(self._on_dl_done)
        self._dl_worker.failed.connect(self._on_dl_err)
        self._dl_worker.start()

    def _on_dl_progress(self, cur: int, tot: int, speed_mb: float) -> None:
        if tot > 0:
            pct = min(99, int(cur * 100 / tot))
            self.prog_bar.setValue(pct)
            self.lbl_state.setText(
                f"正在下载：{cur / 1048576:.1f} / {tot / 1048576:.1f} MB ({pct}%)  ·  {speed_mb:.1f} MB/s"
            )
        else:
            self.lbl_state.setText(f"已下载：{cur / 1048576:.1f} MB  ·  {speed_mb:.1f} MB/s")

    def _on_dl_done(self, exe_path_str: str) -> None:
        self.prog_bar.setValue(100)
        self.lbl_state.setText("下载完成！正在自动安装新版本并重启 SmartCam Studio...")
        self.lbl_state.setStyleSheet("color:#10B981; font-size:13px; font-weight:700;")
        launch_self_upgrade_and_Cleanup(Path(exe_path_str))
        self.accept()
        self.upgrade_ready_to_restart.emit()

    def _on_dl_err(self, err: str) -> None:
        self.btn_action.setEnabled(True)
        self.btn_recheck.setEnabled(True)
        self.lbl_state.setText(err)
        self.lbl_state.setStyleSheet("color:#EF4444; font-size:12.5px; font-weight:600;")

    def closeEvent(self, event) -> None:
        if self._dl_worker is not None and self._dl_worker.isRunning():
            self._dl_worker.cancel()
            self._dl_worker.wait(800)
        super().closeEvent(event)
