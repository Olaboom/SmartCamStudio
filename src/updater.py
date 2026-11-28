"""GitHub Releases version checker, mirror-resilient downloader, and hot self-upgrader."""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import re
import ssl
import subprocess
import sys
import time
import urllib.request

from PySide6.QtCore import QThread, Signal

from src.config import ROOT_DIR
from src.version import APP_VERSION, GITHUB_RELEASES_API, GITHUB_RELEASES_PAGE


def parse_semver(tag: str) -> tuple[int, ...]:
    """Extract numeric version tuple, e.g. 'v2.1.0' -> (2, 1, 0)."""
    nums = [int(x) for x in re.findall(r"\d+", tag or "")]
    while len(nums) < 3:
        nums.append(0)
    return tuple(nums[:4])


def is_newer_version(remote_tag: str, current_ver: str = APP_VERSION) -> bool:
    return parse_semver(remote_tag) > parse_semver(current_ver)


@dataclass
class ReleaseInfo:
    tag_name: str
    name: str
    body: str
    html_url: str
    asset_name: str
    download_url: str
    asset_size: int
    has_update: bool


def fetch_latest_release(current_ver: str = APP_VERSION, timeout: float = 12.0) -> ReleaseInfo:
    """Query GitHub Releases latest endpoint and locate the Windows Setup .exe asset."""
    ctx = ssl.create_default_context()
    req = urllib.request.Request(
        GITHUB_RELEASES_API,
        headers={
            "Accept": "application/vnd.github+json",
            "User-Agent": f"SmartCamStudio-Updater/{current_ver}",
        },
    )
    with urllib.request.urlopen(req, timeout=timeout, context=ctx) as resp:
        data = json.loads(resp.read().decode("utf-8"))

    tag = str(data.get("tag_name", "")).strip()
    name = str(data.get("name") or tag)
    body = str(data.get("body") or "包含性能优化与功能增强。")
    html_url = str(data.get("html_url") or GITHUB_RELEASES_PAGE)

    asset_name = ""
    download_url = ""
    asset_size = 0
    for asset in data.get("assets", []):
        aname = str(asset.get("name", ""))
        if aname.lower().endswith(".exe"):
            asset_name = aname
            download_url = str(asset.get("browser_download_url", ""))
            asset_size = int(asset.get("size", 0))
            break

    return ReleaseInfo(
        tag_name=tag,
        name=name,
        body=body,
        html_url=html_url,
        asset_name=asset_name,
        download_url=download_url,
        asset_size=asset_size,
        has_update=bool(tag and is_newer_version(tag, current_ver)),
    )


class UpdateCheckWorker(QThread):
    """Non-blocking background checker for GitHub Releases."""

    finished_ok = Signal(object)  # ReleaseInfo
    failed = Signal(str)

    def run(self) -> None:
        try:
            info = fetch_latest_release()
            self.finished_ok.emit(info)
        except Exception as exc:
            self.failed.emit(str(exc))


class UpdateDownloadWorker(QThread):
    """Streams the installer .exe onto D:/ROOT_DIR/_updates with mirror fallback and progress signals."""

    progress = Signal(int, int, float)  # downloaded_bytes, total_bytes, speed_mb_s
    finished_ok = Signal(str)           # local_exe_path
    failed = Signal(str)

    def __init__(self, info: ReleaseInfo) -> None:
        super().__init__()
        self.info = info
        self._cancelled = False

    def cancel(self) -> None:
        self._cancelled = True

    def run(self) -> None:
        if not self.info.download_url:
            self.failed.emit("该版本未附带 Windows 安装包附件，请前往 GitHub 页面查看。")
            return

        updates_dir = ROOT_DIR / "_updates"
        updates_dir.mkdir(parents=True, exist_ok=True)
        fname = self.info.asset_name or f"SmartCamStudio_Setup_{self.info.tag_name}.exe"
        dest = updates_dir / fname
        part = dest.with_suffix(".exe.part")

        raw_url = self.info.download_url
        candidate_urls = [
            raw_url,
            f"https://ghfast.top/{raw_url}",
            f"https://gh-proxy.com/{raw_url}",
        ]

        ctx = ssl.create_default_context()
        last_err = ""
        for url in candidate_urls:
            if self._cancelled:
                self.failed.emit("已取消下载")
                return
            try:
                req = urllib.request.Request(url, headers={"User-Agent": f"SmartCamStudio/{APP_VERSION}"})
                with urllib.request.urlopen(req, timeout=25, context=ctx) as resp:
                    total = int(resp.headers.get("Content-Length") or self.info.asset_size or 0)
                    downloaded = 0
                    t0 = time.perf_counter()
                    with part.open("wb") as out:
                        while not self._cancelled:
                            chunk = resp.read(256 * 1024)
                            if not chunk:
                                break
                            out.write(chunk)
                            downloaded += len(chunk)
                            dt = max(time.perf_counter() - t0, 1e-3)
                            speed = (downloaded / (1024.0 * 1024.0)) / dt
                            self.progress.emit(downloaded, total, speed)

                if self._cancelled:
                    part.unlink(missing_ok=True)
                    self.failed.emit("已取消下载")
                    return

                if downloaded < 1_000_000:
                    raise ValueError(f"下载文件不完整 ({downloaded} bytes)")

                part.replace(dest)
                self.finished_ok.emit(str(dest))
                return
            except Exception as exc:
                last_err = str(exc)
                part.unlink(missing_ok=True)

        self.failed.emit(f"下载失败：{last_err}")


def launch_self_upgrade_and_Cleanup(installer_exe: Path) -> None:
    """Spawn a detached helper script that waits for exit, runs silent upgrade, relaunches, and cleans up."""
    if getattr(sys, "frozen", False):
        install_dir = Path(sys.executable).resolve().parent
    else:
        install_dir = Path(r"D:\SmartCamStudio") if Path(r"D:\SmartCamStudio").exists() else Path(r"D:\SmartCamStudio")

    bat_path = installer_exe.parent / "_run_upgrade.bat"
    bat_script = f"""@echo off
chcp 65001 >nul
ping 127.0.0.1 -n 3 >nul
"{installer_exe}" --silent --dir "{install_dir}" --launch
ping 127.0.0.1 -n 3 >nul
del /F /Q "{installer_exe}" >nul 2>&1
del /F /Q "%~f0" >nul 2>&1
"""
    bat_path.write_text(bat_script, encoding="utf-8")
    subprocess.Popen(
        ["cmd.exe", "/c", str(bat_path)],
        cwd=str(installer_exe.parent),
        creationflags=subprocess.CREATE_NO_WINDOW | subprocess.DETACHED_PROCESS,
    )
