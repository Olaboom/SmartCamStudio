"""DPI-aware Windows setup wizard with an independently scrolling form."""
from __future__ import annotations

import ctypes
from ctypes import wintypes
from pathlib import Path
from queue import Empty, SimpleQueue
import subprocess
import sys
import threading
import tkinter as tk
from tkinter import filedialog, font, messagebox, ttk

from src.version import APP_NAME, APP_VERSION


def _work_area(root: tk.Tk) -> tuple[int, int, int, int]:
    spi_get_work_area = 0x0030
    rect = wintypes.RECT()
    if ctypes.windll.user32.SystemParametersInfoW(spi_get_work_area, 0, ctypes.byref(rect), 0):
        return rect.left, rect.top, rect.right, rect.bottom
    return 0, 0, root.winfo_screenwidth(), root.winfo_screenheight()


class SetupWizardApp:
    BG = "#17191B"
    PANEL = "#212426"
    INPUT = "#282D2F"
    TEXT = "#F6F7F7"
    MUTED = "#BBC4C6"
    BORDER = "#778285"
    ACCENT = "#F5BE60"
    ERROR = "#FF9D99"
    SUCCESS = "#8ADBBA"
    ACTION_LABELS = ("立即安装", "正在安装", "重试安装", "完成")

    def __init__(self, default_dir: str, install) -> None:
        try:
            ctypes.windll.shcore.SetProcessDpiAwareness(1)
        except (AttributeError, OSError):
            pass

        self.root = tk.Tk()
        self.root.withdraw()
        self.root.title(f"{APP_NAME} 安装向导")
        icon = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parent.parent / "presets")) / "app.ico"
        if icon.is_file():
            self.root.iconbitmap(str(icon))
        self.root.configure(bg=self.BG)
        self.scale = float(self.root.tk.call("tk", "scaling")) * 72 / 96
        self.font = ("Microsoft YaHei UI", 10)
        self.small_font = ("Microsoft YaHei UI", 9)
        self.install = install
        self.state = "ready"
        self.events = SimpleQueue()

        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(1, weight=1)
        header = tk.Frame(self.root, bg=self.PANEL, padx=self._px(24), pady=self._px(14))
        header.grid(row=0, column=0, sticky="ew")
        tk.Label(
            header, text=APP_NAME, bg=self.PANEL, fg=self.TEXT,
            font=("Microsoft YaHei UI", 16, "bold"), padx=0, pady=0,
        ).pack(anchor="w")
        tk.Label(
            header, text=f"Windows 安装向导 · v{APP_VERSION}", bg=self.PANEL, fg=self.MUTED,
            font=self.small_font, padx=0, pady=0,
        ).pack(anchor="w", pady=(self._px(4), 0))

        self._build_form(default_dir)
        footer = self._build_footer()
        self.root.protocol("WM_DELETE_WINDOW", self._close)
        self.root.bind("<Escape>", self._close)
        self.entry_dir.bind("<Return>", lambda _: self.btn_install.invoke())
        self.root.update_idletasks()
        self._fit_window(header, footer)
        self.root.deiconify()
        self.entry_dir.focus_set()

    def _px(self, size: int) -> int:
        return max(1, round(size * self.scale))

    def _build_form(self, default_dir: str) -> None:
        # Only this row may shrink; it never consumes the action row's height.
        viewport = tk.Frame(self.root, bg=self.BG)
        viewport.grid(row=1, column=0, sticky="nsew")
        viewport.columnconfigure(0, weight=1)
        viewport.rowconfigure(0, weight=1)
        self.canvas = tk.Canvas(viewport, bg=self.BG, height=1, width=1, highlightthickness=0)
        self.canvas.grid(row=0, column=0, sticky="nsew")
        self.scrollbar = ttk.Scrollbar(viewport, orient="vertical", command=self.canvas.yview, takefocus=False)
        self.scrollbar.grid(row=0, column=1, sticky="ns")
        self.scrollbar.grid_remove()
        self.canvas.configure(yscrollcommand=self.scrollbar.set)
        self.body = tk.Frame(self.canvas, bg=self.BG, padx=self._px(24), pady=self._px(16))
        self.body_id = self.canvas.create_window(0, 0, window=self.body, anchor="nw")
        self.body.bind("<Configure>", self._sync_scroll)
        self.canvas.bind("<Configure>", self._sync_scroll)
        self.root.bind("<MouseWheel>", self._scroll)

        self._heading("安装位置")
        dir_row = tk.Frame(self.body, bg=self.BG)
        dir_row.pack(fill="x", pady=(self._px(8), 0))
        dir_row.columnconfigure(0, weight=1)
        self.var_dir = tk.StringVar(value=default_dir)
        self.entry_dir = tk.Entry(
            dir_row, width=12, textvariable=self.var_dir, bg=self.INPUT, fg=self.TEXT,
            disabledbackground=self.INPUT, disabledforeground=self.MUTED,
            insertbackground=self.TEXT, selectbackground=self.ACCENT, selectforeground=self.BG,
            relief="flat", borderwidth=self._px(8), highlightthickness=self._px(2),
            highlightbackground=self.BORDER, highlightcolor=self.ACCENT, font=("Consolas", 10),
        )
        self.entry_dir.grid(row=0, column=0, sticky="nsew", padx=(0, self._px(8)))
        self.btn_browse = self._button(dir_row, "浏览…", self._browse)
        self.btn_browse.grid(row=0, column=1, sticky="ns")
        self.path_error = tk.Label(
            self.body, bg=self.BG, fg=self.ERROR, font=self.small_font, anchor="w", justify="left",
        )
        self.path_error.pack(fill="x", pady=(self._px(2), self._px(10)))
        self.var_dir.trace_add("write", lambda *_: self.path_error.config(text=""))

        self._heading("安装选项")
        self.var_desktop = tk.BooleanVar(value=True)
        self.var_startmenu = tk.BooleanVar(value=True)
        self.var_launch = tk.BooleanVar(value=True)
        self.form_controls = [self.entry_dir, self.btn_browse]
        for text, var in (
            ("创建桌面快捷方式", self.var_desktop),
            ("添加开始菜单与卸载项", self.var_startmenu),
            ("完成后启动 SmartCam Studio", self.var_launch),
        ):
            control = tk.Checkbutton(
                self.body, text=text, variable=var, bg=self.BG, fg=self.TEXT, selectcolor=self.INPUT,
                activebackground=self.BG, activeforeground=self.TEXT, disabledforeground=self.MUTED,
                highlightthickness=self._px(2), highlightbackground=self.BG, highlightcolor=self.ACCENT,
                relief="flat", anchor="w", pady=self._px(4), font=self.font, takefocus=True,
            )
            control.pack(fill="x")
            self.form_controls.append(control)
        for control in self.form_controls:
            control.bind("<FocusIn>", self._reveal_focus, add="+")

    def _build_footer(self) -> tk.Frame:
        style = ttk.Style(self.root)
        style.theme_use("clam")
        style.configure(
            "Setup.Horizontal.TProgressbar",
            troughcolor="#373E40", background=self.ACCENT, bordercolor=self.PANEL,
            lightcolor=self.ACCENT, darkcolor=self.ACCENT, thickness=self._px(6),
        )
        footer = tk.Frame(self.root, bg=self.PANEL, padx=self._px(24), pady=self._px(12))
        footer.grid(row=2, column=0, sticky="ew")
        footer.columnconfigure(0, weight=1)
        feedback = tk.Frame(footer, bg=self.PANEL)
        feedback.grid(row=0, column=0, sticky="ew", padx=(0, self._px(12)))
        self.lbl_status = tk.Label(
            feedback, text="准备就绪", anchor="w", bg=self.PANEL, fg=self.MUTED,
            font=self.small_font, padx=0, pady=0,
        )
        self.lbl_status.pack(fill="x", pady=(0, self._px(6)))
        self.progress = ttk.Progressbar(feedback, style="Setup.Horizontal.TProgressbar", length=self._px(80))
        self.progress.pack(fill="x")
        self.btn_cancel = self._button(footer, "取消", self._close)
        self.btn_cancel.grid(row=0, column=1, padx=(0, self._px(8)), sticky="ns")
        self.btn_install = self._button(footer, self.ACTION_LABELS[0], self._start_install, primary=True)
        self.btn_install.grid(row=0, column=2, sticky="ns")
        return footer

    def _heading(self, text: str) -> None:
        tk.Label(
            self.body, text=text, bg=self.BG, fg=self.TEXT, padx=0, pady=0,
            font=(*self.font, "bold"),
        ).pack(anchor="w")

    def _button(self, parent: tk.Widget, text: str, command, *, primary: bool = False) -> tk.Button:
        bg = self.ACCENT if primary else self.INPUT
        fg = "#201807" if primary else self.TEXT
        face = (*self.font, "bold") if primary else self.font
        width = 0
        if primary:
            metrics = font.Font(root=self.root, font=face)
            pixels = max(metrics.measure(label) for label in self.ACTION_LABELS) + self._px(12)
            unit = max(1, metrics.measure("0"))
            width = (pixels + unit - 1) // unit
        button = tk.Button(
            parent, text=text, command=command, font=face, width=width, bg=bg, fg=fg,
            activebackground="#FFD684" if primary else "#3D4548", activeforeground=fg,
            disabledforeground="#634D2C" if primary else self.MUTED, relief="flat", borderwidth=0,
            highlightthickness=self._px(2), highlightbackground=bg if primary else self.BORDER,
            highlightcolor="#FFFFFF", padx=self._px(12), pady=self._px(8), cursor="hand2", takefocus=True,
        )
        button.bind("<Return>", lambda _: button.invoke())
        return button

    def _fit_window(self, header: tk.Frame, footer: tk.Frame) -> None:
        left, top, right, bottom = _work_area(self.root)
        available_width = max(1, right - left - self._px(24))
        available_height = max(1, bottom - top - self._px(48))
        chrome_height = header.winfo_reqheight() + footer.winfo_reqheight()
        width = min(self._px(560), available_width)
        height = min(chrome_height + self.body.winfo_reqheight(), available_height)
        min_width = min(max(self._px(400), footer.winfo_reqwidth()), width)
        self.root.minsize(min_width, min(chrome_height + self._px(96), height))
        x = left + (right - left - width) // 2
        y = top + (available_height - height) // 2
        self.root.geometry(f"{width}x{height}+{x}+{y}")

    def _sync_scroll(self, _event=None) -> None:
        width = self.canvas.winfo_width()
        if int(float(self.canvas.itemcget(self.body_id, "width"))) != width:
            self.canvas.itemconfigure(self.body_id, width=width)
        wrap = max(1, width - 2 * self._px(24))
        if int(self.path_error.cget("wraplength")) != wrap:
            self.path_error.configure(wraplength=wrap)
        height = self.body.winfo_reqheight()
        self.canvas.configure(scrollregion=(0, 0, width, height))
        if height > self.canvas.winfo_height():
            self.scrollbar.grid()
        else:
            self.scrollbar.grid_remove()
            self.canvas.yview_moveto(0)

    def _scroll(self, event) -> None:
        if self.scrollbar.winfo_ismapped() and event.delta:
            steps = max(1, abs(event.delta) // 120)
            self.canvas.yview_scroll(-steps if event.delta > 0 else steps, "units")

    def _reveal_focus(self, event) -> None:
        widget = event.widget
        offset = widget.winfo_rooty() - self.canvas.winfo_rooty()
        viewport_height = self.canvas.winfo_height()
        if offset < 0 or offset + widget.winfo_height() > viewport_height:
            absolute = widget.winfo_rooty() - self.body.winfo_rooty()
            target = absolute if offset < 0 else absolute + widget.winfo_height() - viewport_height
            self.canvas.yview_moveto(target / self.body.winfo_reqheight())

    def _browse(self) -> None:
        chosen = filedialog.askdirectory(parent=self.root, initialdir=self.var_dir.get(), title="选择安装文件夹")
        if chosen:
            path = Path(chosen)
            self.var_dir.set(str(path if path.name.lower() == "smartcamstudio" else path / "SmartCamStudio"))

    def _start_install(self) -> None:
        if self.state != "ready":
            return
        target = Path(self.var_dir.get().strip().strip('"'))
        try:
            if target.is_absolute():
                target = target.resolve()
        except (OSError, ValueError, RuntimeError):
            self.path_error.config(text="无法访问该安装位置，请选择其他目录。")
            self.entry_dir.focus_set()
            return
        if not target.is_absolute() or target == Path(target.anchor):
            self.path_error.config(text="请输入完整路径，不能直接使用盘符根目录。")
            self.entry_dir.focus_set()
            return
        self.path_error.config(text="")
        desktop, startmenu, launch = self.var_desktop.get(), self.var_startmenu.get(), self.var_launch.get()
        self.state = "installing"
        self._set_form_enabled(False)
        self.btn_install.config(state="disabled", text=self.ACTION_LABELS[1])
        self.btn_cancel.config(state="disabled")
        self.lbl_status.config(text="准备安装", fg=self.MUTED)
        self.progress.config(value=0)

        def report(current: int, total: int, _name: str) -> None:
            self.events.put(("progress", min(99, current * 100 // total)))

        def worker() -> None:
            try:
                exe = self.install(
                    install_dir=target, make_desktop=desktop, make_startmenu=startmenu,
                    register_uninstall=startmenu, progress_cb=report,
                )
                self.events.put(("done", (exe, launch)))
            except Exception as exc:
                self.events.put(("error", str(exc)))

        threading.Thread(target=worker, daemon=True).start()
        self.root.after(50, self._poll_events)

    def _set_form_enabled(self, enabled: bool) -> None:
        for widget in self.form_controls:
            widget.config(state="normal" if enabled else "disabled")

    def _poll_events(self) -> None:
        while True:
            try:
                kind, value = self.events.get_nowait()
            except Empty:
                self.root.after(50, self._poll_events)
                return
            if kind == "progress":
                self.progress.config(value=value)
                self.lbl_status.config(text=f"安装中 {value}%")
            elif kind == "done":
                self._on_done(*value)
                return
            else:
                self._on_error(value)
                return

    def _on_done(self, exe: Path, launch: bool) -> None:
        self.state = "done"
        self.progress.config(value=100)
        self.lbl_status.config(text="安装完成", fg=self.SUCCESS)
        self.btn_cancel.grid_remove()
        self.btn_install.config(state="normal", text=self.ACTION_LABELS[3], command=self._close)
        self.btn_install.focus_set()
        if launch:
            try:
                subprocess.Popen([str(exe)], cwd=str(exe.parent))
            except OSError as exc:
                messagebox.showwarning("已安装，未能启动", str(exc), parent=self.root)

    def _on_error(self, error: str) -> None:
        self.state = "ready"
        self.lbl_status.config(text="安装失败", fg=self.ERROR)
        self.progress.config(value=0)
        self._set_form_enabled(True)
        self.btn_cancel.config(state="normal")
        self.btn_install.config(state="normal", text=self.ACTION_LABELS[2])
        messagebox.showerror("安装错误", error, parent=self.root)
        self.entry_dir.focus_set()

    def _close(self, _event=None) -> None:
        if self.state != "installing":
            self.root.destroy()

    def run(self) -> None:
        self.root.mainloop()
