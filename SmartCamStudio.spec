# -*- mode: python ; coding: utf-8 -*-
from PyInstaller.utils.hooks import collect_data_files, collect_dynamic_libs

ort_bins = collect_dynamic_libs("onnxruntime")
vcam_bins = collect_dynamic_libs("pyvirtualcam")
vcam_datas = collect_data_files("pyvirtualcam")

a = Analysis(
    ["main.py"],
    pathex=["D:\\Projects\\SmartCamStudio"],
    binaries=ort_bins + vcam_bins,
    datas=[
        ("models", "models"),
        ("presets", "presets"),
        ("drivers", "drivers"),
    ] + vcam_datas,
    hiddenimports=[
        "comtypes",
        "comtypes.client",
        "comtypes.persist",
        "onnxruntime.capi._pybind_state",
        "pyvirtualcam",
        "PySide6.QtMultimedia",
        "PySide6.QtNetwork",
    ],
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[
        "PySide6.QtWebEngineCore",
        "PySide6.QtWebEngineWidgets",
        "PySide6.QtWebEngineQuick",
        "PySide6.QtQml",
        "PySide6.QtQuick",
        "PySide6.QtQuickWidgets",
        "PySide6.Qt3DCore",
        "PySide6.Qt3DRender",
        "PySide6.QtPdf",
        "PySide6.QtCharts",
        "PySide6.QtDataVisualization",
        "matplotlib",
        "scipy",
        "sympy",
        "pytest",
    ],
    noarchive=False,
    optimize=1,
)
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="SmartCamStudio",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    icon="presets\\app.ico",
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name="SmartCamStudio",
)
