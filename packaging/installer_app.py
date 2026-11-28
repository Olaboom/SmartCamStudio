"""Graphical & Silent Self-Extracting Windows Setup Wizard for SmartCam Studio.

Reads the ZIP payload appended directly to the end of its own .exe binary via
`zipfile.ZipFile(PayloadSource)` so zero payload MBs are unpacked into C: Temp!
"""
from __future__ import annotations

import argparse
import ctypes
import os
from pathlib import Path
import shutil
import subprocess
import sys
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
import winreg
import zipfile

APP_NAME = "SmartCam Studio"
APP_VERSION = "2.1.0"
APP_EXE_NAME = "SmartCamStudio.exe"
UNINSTALL_KEY = r"Software\Microsoft\Windows\CurrentVersion\Uninstall\SmartCamStudio"


def _default_install_dir() -> str:
    if Path("D:\\").exists():
        return r"D:\SmartCamStudio"
    local = os.environ.get("LOCALAPPDATA", str(Path.home()))
    return str(Path(local) / "Programs" / "SmartCamStudio")


def _find_payload_zip() -> Path:
    exe_path = Path(sys.executable).resolve()
    if getattr(sys, "frozen", False) and zipfile.is_zipfile(exe_path):
        return exe_path
    sibling = Path(__file__).resolve().parent.parent / "release" / "payload.zip"
    if sibling.exists():
        return sibling
    raise FileNotFoundError("安装包内未找到程序数据包 (payload.zip)。")


def _stop_running_instances() -> None:
    subprocess.run(
        ["taskkill", "/F", "/IM", APP_EXE_NAME],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        creationflags=subprocess.CREATE_NO_WINDOW,
    )


def _create_shortcut(lnk_path: Path, target_exe: Path, work_dir: Path, icon_path: Path, desc: str) -> None:
    lnk_path.parent.mkdir(parents=True, exist_ok=True)
    ps_cmd = (
        f'$ws = New-Object -ComObject WScript.Shell; '
        f'$s = $ws.CreateShortcut("{lnk_path}"); '
        f'$s.TargetPath = "{target_exe}"; '
        f'$s.WorkingDirectory = "{work_dir}"; '
        f'$s.IconLocation = "{icon_path},0"; '
        f'$s.Description = "{desc}"; '
        f'$s.Save()'
    )
    subprocess.run(
        ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", ps_cmd],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        creationflags=subprocess.CREATE_NO_WINDOW,
    )


def _write_uninstaller_and_registry(install_dir: Path, target_exe: Path, icon_path: Path) -> None:
    uninst_bat = install_dir / "Uninstall_SmartCam.bat"
    desk_lnk = Path(os.path.expanduser("~")) / "Desktop" / f"{APP_NAME}.lnk"
    start_dir = Path(os.environ.get("APPDATA", "")) / r"Microsoft\Windows\Start Menu\Programs" / APP_NAME

    bat_content = f"""@echo off
chcp 65001 >nul
echo 正在关闭并卸载 {APP_NAME}...
taskkill /F /IM "{APP_EXE_NAME}" >nul 2>&1
del /F /Q "{desk_lnk}" >nul 2>&1
rmdir /S /Q "{start_dir}" >nul 2>&1
reg delete "HKCU\\{UNINSTALL_KEY}" /f >nul 2>&1
start "" /b cmd /c "ping 127.0.0.1 -n 2 >nul & rmdir /S /Q \"{install_dir}\""
exit
"""
    uninst_bat.write_text(bat_content, encoding="utf-8")

    try:
        with winreg.CreateKey(winreg.HKEY_CURRENT_USER, UNINSTALL_KEY) as key:
            winreg.SetValueEx(key, "DisplayName", 0, winreg.REG_SZ, APP_NAME)
            winreg.SetValueEx(key, "DisplayVersion", 0, winreg.REG_SZ, APP_VERSION)
            winreg.SetValueEx(key, "Publisher", 0, winreg.REG_SZ, "SmartCam Studio")
            winreg.SetValueEx(key, "DisplayIcon", 0, winreg.REG_SZ, str(icon_path if icon_path.exists() else target_exe))
            winreg.SetValueEx(key, "InstallLocation", 0, winreg.REG_SZ, str(install_dir))
            winreg.SetValueEx(key, "UninstallString", 0, winreg.REG_SZ, f'"{uninst_bat}"')
            winreg.SetValueEx(key, "NoModify", 0, winreg.REG_DWORD, 1)
            winreg.SetValueEx(key, "NoRepair", 0, winreg.REG_DWORD, 1)
    except Exception:
        pass


def perform_install(
    install_dir: Path,
    make_desktop: bool = True,
    make_startmenu: bool = True,
    register_uninstall: bool = True,
    progress_cb=None,
) -> Path:
    payload = _find_payload_zip()
    _stop_running_instances()

    # Preserve existing user config.json across upgrades
    saved_cfg: bytes | None = None
    cfg_file = install_dir / "config.json"
    if cfg_file.exists():
        try:
            saved_cfg = cfg_file.read_bytes()
        except Exception:
            pass

    install_dir.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(payload, "r") as zf:
        members = zf.infolist()
        total = max(len(members), 1)
        for idx, member in enumerate(members, 1):
            for attempt in range(6):
                try:
                    zf.extract(member, install_dir)
                    break
                except PermissionError:
                    if attempt == 5:
                        raise
                    _stop_running_instances()
                    import time as _t
                    _t.sleep(0.6)
            if progress_cb and (idx % 8 == 0 or idx == total):
                progress_cb(idx, total, member.filename)

    if saved_cfg is not None:
        cfg_file.write_bytes(saved_cfg)

    target_exe = install_dir / APP_EXE_NAME
    icon_candidates = [
        install_dir / "_internal" / "presets" / "app.ico",
        install_dir / "presets" / "app.ico",
        target_exe,
    ]
    icon_path = next((p for p in icon_candidates if p.exists()), target_exe)

    if make_desktop:
        # Resolve Windows real Desktop folder (handles OneDrive / D: redirected desktop)
        res = subprocess.run(
            ["powershell", "-NoProfile", "-Command", "[Environment]::GetFolderPath('Desktop')"],
            capture_output=True,
            text=True,
            creationflags=subprocess.CREATE_NO_WINDOW,
        )
        desk_dir = Path(res.stdout.strip()) if res.stdout.strip() else (Path.home() / "Desktop")
        _create_shortcut(desk_dir / f"{APP_NAME}.lnk", target_exe, install_dir, icon_path, "SmartCam Studio 智能虚拟摄像头")

    if make_startmenu:
        sm_dir = Path(os.environ.get("APPDATA", str(Path.home()))) / r"Microsoft\Windows\Start Menu\Programs" / APP_NAME
        _create_shortcut(sm_dir / f"{APP_NAME}.lnk", target_exe, install_dir, icon_path, "SmartCam Studio 智能虚拟摄像头")

    if register_uninstall:
        _write_uninstaller_and_registry(install_dir, target_exe, icon_path)

    return target_exe


class SetupWizardApp:
    def __init__(self) -> None:
        try:
            ctypes.windll.shcore.SetProcessDpiAwareness(1)
        except Exception:
            pass

        self.root = tk.Tk()
        self.root.title(f"{APP_NAME} v{APP_VERSION} 安装向导")
        self.root.geometry("580x400")
        self.root.resizable(False, False)
        self.root.configure(bg="#0E1013")

        style = ttk.Style(self.root)
        style.theme_use("clam")
        style.configure(
            "Amber.Horizontal.TProgressbar",
            troughcolor="#1E222A",
            background="#F59E0B",
            bordercolor="#1E222A",
            lightcolor="#F59E0B",
            darkcolor="#D97706",
            thickness=10,
        )

        # Header
        hdr = tk.Frame(self.root, bg="#15181E", height=84)
        hdr.pack(fill="x")
        hdr.pack_propagate(False)
        tk.Label(
            hdr,
            text=f"{APP_NAME}  v{APP_VERSION}",
            fg="#F9FAFB",
            bg="#15181E",
            font=("Microsoft YaHei UI", 16, "bold"),
        ).place(x=26, y=18)
        tk.Label(
            hdr,
            text="AI 发丝级抠像 · 478点人像美颜 · 搞怪特效 · 1€ 满帧30FPS追踪",
            fg="#9CA3AF",
            bg="#15181E",
            font=("Microsoft YaHei UI", 9),
        ).place(x=28, y=52)

        # Body
        body = tk.Frame(self.root, bg="#0E1013", padx=28, pady=20)
        body.pack(fill="both", expand=True)

        tk.Label(body, text="安装目标路径（默认推荐 D 盘，零占 C 盘）：", fg="#E5E7EB", bg="#0E1013", font=("Microsoft YaHei UI", 10, "bold")).pack(anchor="w")

        dir_row = tk.Frame(body, bg="#0E1013", pady=8)
        dir_row.pack(fill="x")
        self.var_dir = tk.StringVar(value=_default_install_dir())
        self.entry_dir = tk.Entry(
            dir_row,
            textvariable=self.var_dir,
            bg="#171A20",
            fg="#F3F4F6",
            insertbackground="#F59E0B",
            relief="flat",
            highlightthickness=1,
            highlightbackground="#2E3441",
            highlightcolor="#F59E0B",
            font=("Consolas", 10),
        )
        self.entry_dir.pack(side="left", fill="x", expand=True, ipady=6, padx=(0, 8))

        self.btn_browse = tk.Button(
            dir_row,
            text="浏览...",
            command=self._browse,
            bg="#20242D",
            fg="#E5E7EB",
            activebackground="#2C3240",
            activeforeground="#FFFFFF",
            relief="flat",
            padx=14,
            pady=4,
            cursor="hand2",
            font=("Microsoft YaHei UI", 9),
        )
        self.btn_browse.pack(side="right")

        # Options
        opts = tk.Frame(body, bg="#0E1013", pady=8)
        opts.pack(fill="x")
        self.var_desktop = tk.BooleanVar(value=True)
        self.var_startmenu = tk.BooleanVar(value=True)
        self.var_launch = tk.BooleanVar(value=True)

        for text, var in [
            ("在桌面创建快捷方式 (SmartCam Studio)", self.var_desktop),
            ("添加到 Windows 开始菜单与卸载列表", self.var_startmenu),
            ("安装完成后立即启动 SmartCam Studio", self.var_launch),
        ]:
            cb = tk.Checkbutton(
                opts,
                text=text,
                variable=var,
                bg="#0E1013",
                fg="#D1D5DB",
                selectcolor="#171A20",
                activebackground="#0E1013",
                activeforeground="#F9FAFB",
                font=("Microsoft YaHei UI", 9),
            )
            cb.pack(anchor="w", pady=2)

        # Progress
        self.lbl_status = tk.Label(body, text="准备就绪，点击「立即安装」开始部署。", fg="#9CA3AF", bg="#0E1013", font=("Microsoft YaHei UI", 9))
        self.lbl_status.pack(anchor="w", pady=(10, 4))
        self.progress = ttk.Progressbar(body, style="Amber.Horizontal.TProgressbar", mode="determinate", maximum=100)
        self.progress.pack(fill="x")

        # Footer button
        foot = tk.Frame(self.root, bg="#15181E", height=58)
        foot.pack(fill="x", side="bottom")
        foot.pack_propagate(False)

        self.btn_install = tk.Button(
            foot,
            text="立即安装",
            command=self._start_install,
            bg="#D97706",
            fg="#FFFFFF",
            activebackground="#F59E0B",
            activeforeground="#0E1013",
            relief="flat",
            padx=26,
            pady=6,
            cursor="hand2",
            font=("Microsoft YaHei UI", 10, "bold"),
        )
        self.btn_install.pack(side="right", padx=24, pady=11)

    def _browse(self) -> None:
        chosen = filedialog.askdirectory(initialdir=self.var_dir.get(), title="选择安装文件夹")
        if chosen:
            p = Path(chosen)
            if p.name.lower() != "smartcamstudio":
                p = p / "SmartCamStudio"
            self.var_dir.set(str(p))

    def _start_install(self) -> None:
        target = Path(self.var_dir.get().strip())
        self.btn_install.config(state="disabled", text="正在安装...")
        self.btn_browse.config(state="disabled")
        self.entry_dir.config(state="disabled")

        def _worker() -> None:
            try:
                def _on_prog(cur: int, tot: int, name: str) -> None:
                    pct = int(cur * 100 / tot)
                    short = Path(name).name
                    self.root.after(0, lambda p=pct, s=short: (
                        self.progress.config(value=p),
                        self.lbl_status.config(text=f"正在释放文件 ({p}%): {s}"),
                    ))

                exe_out = perform_install(
                    install_dir=target,
                    make_desktop=self.var_desktop.get(),
                    make_startmenu=self.var_startmenu.get(),
                    register_uninstall=self.var_startmenu.get(),
                    progress_cb=_on_prog,
                )
                self.root.after(0, lambda: self._on_done(exe_out))
            except Exception as exc:
                self.root.after(0, lambda e=str(exc): self._on_error(e))

        threading.Thread(target=_worker, daemon=True).start()

    def _on_done(self, exe_out: Path) -> None:
        self.progress.config(value=100)
        self.lbl_status.config(text=f"安装完成：{exe_out.parent}", fg="#10B981")
        if self.var_launch.get() and exe_out.exists():
            subprocess.Popen([str(exe_out)], cwd=str(exe_out.parent))
        self.btn_install.config(state="normal", text="完成并关闭", bg="#059669", command=self.root.destroy)

    def _on_error(self, err: str) -> None:
        self.lbl_status.config(text=f"安装失败：{err}", fg="#EF4444")
        self.btn_install.config(state="normal", text="重试安装")
        messagebox.showerror("安装错误", err)

    def run(self) -> None:
        self.root.mainloop()


def main() -> int:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--silent", action="store_true")
    parser.add_argument("--dir", type=str, default="")
    parser.add_argument("--no-shortcuts", action="store_true")
    parser.add_argument("--launch", action="store_true")
    args, _ = parser.parse_known_args()

    if args.silent:
        try:
            dest = Path(args.dir) if args.dir else Path(_default_install_dir())
            exe = perform_install(
                install_dir=dest,
                make_desktop=not args.no_shortcuts,
                make_startmenu=not args.no_shortcuts,
                register_uninstall=not args.no_shortcuts,
            )
            if args.launch and exe.exists():
                subprocess.Popen([str(exe)], cwd=str(exe.parent))
            return 0
        except Exception as exc:
            try:
                (Path(args.dir or ".") / "install_error.log").write_text(str(exc), encoding="utf-8")
            except Exception:
                pass
            return 1

    SetupWizardApp().run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
