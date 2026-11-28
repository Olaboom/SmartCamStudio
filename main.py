"""Entry point for SmartCam Studio with Single-Instance IPC wakeup."""
from __future__ import annotations

import sys
from PySide6.QtNetwork import QLocalServer, QLocalSocket
from PySide6.QtWidgets import QApplication

from scripts.download_models import ensure_assets
from src.camera.virtual_out import ensure_virtualcam_driver_registered
from src.config import AppConfig
from src.ui.main_window import MainWindow
from src.ui.tray import SystemTrayController

IPC_SERVER_NAME = "SmartCamStudio_SingleInstance_v2"


def _notify_existing_instance() -> bool:
    """If an instance is already running in tray/background, wake its window and return True."""
    sock = QLocalSocket()
    sock.connectToServer(IPC_SERVER_NAME)
    if sock.waitForConnected(250):
        sock.write(b"SHOW")
        sock.flush()
        sock.waitForBytesWritten(250)
        sock.disconnectFromServer()
        return True
    return False


def main() -> int:
    app = QApplication(sys.argv)
    app.setApplicationName("SmartCam Studio")
    app.setQuitOnLastWindowClosed(False)

    if _notify_existing_instance():
        return 0

    if not getattr(sys, "frozen", False):
        ensure_assets()

    ensure_virtualcam_driver_registered()

    QLocalServer.removeServer(IPC_SERVER_NAME)
    ipc_server = QLocalServer(app)
    ipc_server.listen(IPC_SERVER_NAME)

    cfg = AppConfig.load()
    win = MainWindow(cfg)

    def _bring_to_front() -> None:
        win.showNormal()
        win.raise_()
        win.activateWindow()

    def _on_ipc_conn() -> None:
        conn = ipc_server.nextPendingConnection()
        if conn is not None:
            conn.waitForReadyRead(100)
            _bring_to_front()
            conn.close()

    ipc_server.newConnection.connect(_on_ipc_conn)

    tray = SystemTrayController(win)
    tray.show_requested.connect(_bring_to_front)
    tray.toggle_vcam_requested.connect(win.toggle_vcam_external)
    tray.toggle_autoframe_requested.connect(win.toggle_autoframe_external)
    tray.check_update_requested.connect(win.open_update_dialog)
    tray.quit_requested.connect(lambda: (ipc_server.close(), win.request_quit(), app.quit()))

    win.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
