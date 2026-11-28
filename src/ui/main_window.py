"""Pro Max Optical Studio Console UI for SmartCam Studio (Beauty + Funny FX + 1€ Tracking)."""
from __future__ import annotations

from pathlib import Path
from PySide6.QtCore import QEvent, QTimer, Qt
from PySide6.QtGui import QCloseEvent, QColor, QHideEvent, QImage, QShowEvent
from PySide6.QtWidgets import (
    QColorDialog,
    QComboBox,
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from src.camera.capture import QtCameraCapture, list_physical_cameras
from src.config import PRESETS_DIR, AppConfig
from src.pipeline.processor import VideoProcessor
from src.ui.microphone import MicrophoneBar
from src.ui.preview_widget import PreviewWidget
from src.ui.tray import create_camera_icon
from src.ui.update_dialog import UpdateDialog, UsageGuideDialog
from src.ui.widgets import BackdropTile, LabeledSlider, SegmentedBar, SwitchRow
from src.updater import ReleaseInfo, UpdateCheckWorker
from src.version import APP_VERSION
from src.vision.beauty import BEAUTY_PRESETS
from src.vision.funny_fx import FUNNY_SPECS

PRO_STUDIO_QSS = """
QMainWindow, QWidget#RootCanvas, QWidget#ScrollBody {
    background-color: #0E1013;
    color: #F3F4F6;
    font-family: 'Segoe UI Variable Display', 'Microsoft YaHei UI', sans-serif;
    font-size: 13px;
}
QLabel {
    background: transparent;
    color: #E5E7EB;
}
QFrame#HeaderBar {
    background-color: #14171C;
    border-bottom: 1px solid #232730;
}
QFrame#DeckCard {
    background-color: #171A20;
    border: 1px solid #252A34;
    border-radius: 12px;
}
QFrame#ControlBar {
    background-color: #15181E;
    border: 1px solid #242933;
    border-radius: 12px;
}
QFrame#SegmentedContainer {
    background-color: #15181E;
    border: 1px solid #252A34;
    border-radius: 10px;
}
QPushButton {
    background-color: #20242D;
    color: #E5E7EB;
    border: 1px solid #2E3441;
    border-radius: 8px;
    padding: 7px 14px;
    font-weight: 600;
}
QPushButton:hover {
    background-color: #282D38;
    border-color: #3E4656;
}
QPushButton:pressed {
    background-color: #1B1E26;
}
QPushButton#SegBtn {
    background: transparent;
    border: none;
    border-radius: 7px;
    padding: 7px 6px;
    color: #9CA3AF;
    font-size: 12.5px;
    font-weight: 600;
}
QPushButton#SegBtn:hover {
    color: #E5E7EB;
}
QPushButton#SegBtn:checked {
    background-color: #262B36;
    color: #F59E0B;
    border: 1px solid #3A4150;
}
QPushButton#TallyOn {
    background-color: #065F46;
    border: 1px solid #10B981;
    color: #ECFDF5;
    padding: 8px 18px;
    border-radius: 9px;
}
QPushButton#TallyOn:hover {
    background-color: #047857;
}
QPushButton#TallyOff {
    background-color: #20242D;
    border: 1px solid #374151;
    color: #D1D5DB;
    padding: 8px 18px;
    border-radius: 9px;
}
QPushButton#AmberPill {
    background-color: #2B2315;
    border: 1px solid #D97706;
    color: #FBBF24;
}
QPushButton#RosePill {
    background-color: #311626;
    border: 1px solid #EC4899;
    color: #F9A8D4;
}
QPushButton#MicOverdrive:checked {
    background-color: #311626;
    border-color: #EC4899;
    color: #F9A8D4;
}
QPushButton#MicOverdrive:disabled {
    color: #808895;
    background-color: #191D24;
}
QComboBox {
    background-color: #1E222A;
    border: 1px solid #2E3441;
    border-radius: 8px;
    padding: 6px 12px;
    color: #F3F4F6;
    font-weight: 500;
    min-width: 155px;
}
QComboBox:hover {
    border-color: #4B5563;
}
QComboBox::drop-down {
    border: none;
    width: 22px;
}
QComboBox QAbstractItemView {
    background-color: #171A20;
    border: 1px solid #2E3441;
    selection-background-color: #262B36;
    selection-color: #F59E0B;
    color: #F3F4F6;
    outline: 0;
}
QSlider::groove:horizontal {
    height: 5px;
    background: #252A34;
    border-radius: 2px;
}
QSlider::sub-page:horizontal {
    background: #F59E0B;
    border-radius: 2px;
}
QSlider::handle:horizontal {
    background: #F9FAFB;
    border: 2px solid #F59E0B;
    width: 13px;
    height: 13px;
    margin: -5px 0;
    border-radius: 7px;
}
QSlider::handle:horizontal:hover {
    background: #FFFFFF;
}
QScrollArea {
    background: transparent;
    border: none;
}
QScrollBar:vertical {
    background: transparent;
    width: 6px;
    margin: 2px;
}
QScrollBar::handle:vertical {
    background: #2E3441;
    border-radius: 3px;
    min-height: 24px;
}
"""


class MainWindow(QMainWindow):
    def __init__(self, cfg: AppConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self._force_quit = False
        self._camera_enabled = False
        self._enhancer_sliders: dict[str, LabeledSlider] = {}
        self._beauty_sliders: dict[str, LabeledSlider] = {}
        self._tiles: list[tuple[str, str, BackdropTile]] = []
        self._funny_tiles: list[tuple[str, BackdropTile]] = []
        self._last_gpu_sub = ""
        self._last_vcam_hint = ""
        self._cached_release: ReleaseInfo | None = None
        self._bg_update_worker: UpdateCheckWorker | None = None

        # Debounced config writer eliminates disk I/O stalls during live slider drags
        self._save_timer = QTimer(self)
        self._save_timer.setSingleShot(True)
        self._save_timer.setInterval(350)
        self._save_timer.timeout.connect(self.cfg.save)

        self.setWindowTitle("SmartCam Studio")
        self.setWindowIcon(create_camera_icon())
        self.resize(1320, 800)
        self.setStyleSheet(PRO_STUDIO_QSS)

        self.camera = QtCameraCapture(self)
        self.camera.lock_full_fps = self.cfg.lock_full_fps

        self.processor = VideoProcessor(self.cfg, self.camera)
        self.processor.frame_ready.connect(self._on_frame_ready)

        self._build_ui()

        # Sync camera status message onto PreviewWidget while awaiting initial hardware frame
        self._cam_watch = QTimer(self)
        self._cam_watch.setInterval(800)
        self._cam_watch.timeout.connect(self._sync_cam_waiting_hint)
        self._cam_watch.start()

        # Silent startup check for newer GitHub Releases after 3.5 seconds
        QTimer.singleShot(3500, self._run_silent_update_check)

    def _sync_cam_waiting_hint(self) -> None:
        if not self._camera_enabled:
            return
        self._refresh_vcam_btn()
        if self.camera.last_error:
            self.preview.set_waiting_message(self.camera.last_error)
        else:
            self.preview.set_waiting_message("正在连接镜头与 GPU 引擎...")

    def _schedule_save(self) -> None:
        self._save_timer.start()

    def _build_ui(self) -> None:
        root = QWidget()
        root.setObjectName("RootCanvas")
        self.setCentralWidget(root)
        vbox = QVBoxLayout(root)
        vbox.setContentsMargins(0, 0, 0, 0)
        vbox.setSpacing(0)

        # ── 1. Precision Header Bar ──────────────────────────────────────────
        header = QFrame()
        header.setObjectName("HeaderBar")
        header_lay = QVBoxLayout(header)
        header_lay.setContentsMargins(22, 10, 22, 10)
        header_lay.setSpacing(8)
        brand_row = QHBoxLayout()
        brand_row.setSpacing(10)
        header_lay.addLayout(brand_row)
        h_lay = QHBoxLayout()
        h_lay.setSpacing(14)
        header_lay.addLayout(h_lay)

        brand_col = QVBoxLayout()
        brand_col.setSpacing(1)
        lbl_brand = QLabel(f"SmartCam Studio  v{APP_VERSION}")
        lbl_brand.setStyleSheet("font-size:16px; font-weight:700; color:#F9FAFB;")
        self.lbl_gpu_sub = QLabel("摄像头已关闭")
        self.lbl_gpu_sub.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.lbl_gpu_sub.setStyleSheet("font-size:11px; color:#8B93A4;")
        brand_col.addWidget(lbl_brand)
        brand_col.addWidget(self.lbl_gpu_sub)
        brand_row.addLayout(brand_col, stretch=1)

        self.btn_update = QPushButton("检查更新")
        self.btn_update.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_update.clicked.connect(self.open_update_dialog)
        brand_row.addWidget(self.btn_update)

        btn_guide = QPushButton("调用指南")
        btn_guide.setCursor(Qt.CursorShape.PointingHandCursor)
        btn_guide.clicked.connect(self.open_usage_guide)
        brand_row.addWidget(btn_guide)

        lbl_cam = QLabel("视频源")
        lbl_cam.setStyleSheet("color:#9CA3AF; font-size:12px; font-weight:600;")
        h_lay.addWidget(lbl_cam)

        self.combo_cam = QComboBox()
        self.combo_cam.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.combo_cam.setMinimumContentsLength(14)
        self._populate_cameras(initial=True)
        self.combo_cam.currentIndexChanged.connect(self._on_camera_changed)
        h_lay.addWidget(self.combo_cam)

        btn_rescan = QPushButton("重扫设备")
        btn_rescan.setCursor(Qt.CursorShape.PointingHandCursor)
        btn_rescan.clicked.connect(lambda: self._populate_cameras(initial=False))
        h_lay.addWidget(btn_rescan)

        lbl_res = QLabel("画幅")
        lbl_res.setStyleSheet("color:#9CA3AF; font-size:12px; font-weight:600;")
        h_lay.addWidget(lbl_res)

        self.combo_res = QComboBox()
        self.combo_res.setMinimumWidth(135)
        res_opts = [
            (1280, 720, "720p · 极速推荐"),
            (1920, 1080, "1080p · 全高清"),
            (640, 480, "480p · 4:3"),
        ]
        for i, (rw, rh, txt) in enumerate(res_opts):
            self.combo_res.addItem(txt, (rw, rh))
            if (rw, rh) == (self.cfg.width, self.cfg.height):
                self.combo_res.setCurrentIndex(i)
        self.combo_res.currentIndexChanged.connect(self._on_res_changed)
        h_lay.addWidget(self.combo_res)

        self.btn_camera = QPushButton("开启摄像头")
        self.btn_camera.clicked.connect(self._toggle_camera)
        h_lay.addWidget(self.btn_camera)

        self.btn_vcam = QPushButton()
        self.btn_vcam.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_vcam.clicked.connect(self._on_toggle_vcam)
        self._refresh_vcam_btn()
        h_lay.addWidget(self.btn_vcam)
        h_lay.addStretch(1)

        vbox.addWidget(header)

        # ── 2. Studio Workspace (Left Optical Viewfinder + Right Inspector) ──
        workspace = QHBoxLayout()
        workspace.setContentsMargins(20, 18, 20, 18)
        workspace.setSpacing(18)

        mon_col = QVBoxLayout()
        mon_col.setSpacing(12)

        self.preview = PreviewWidget()
        mon_col.addWidget(self.preview, stretch=1)

        ctrl_strip = QFrame()
        ctrl_strip.setObjectName("ControlBar")
        cs_lay = QHBoxLayout(ctrl_strip)
        cs_lay.setContentsMargins(16, 10, 16, 10)
        cs_lay.setSpacing(10)

        self.btn_af_pill = QPushButton()
        self.btn_af_pill.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_af_pill.clicked.connect(lambda: self._set_autoframe(not self.cfg.auto_frame_enabled))
        self._refresh_af_pill()
        cs_lay.addWidget(self.btn_af_pill)

        self.btn_beauty_pill = QPushButton()
        self.btn_beauty_pill.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_beauty_pill.clicked.connect(lambda: self._set_beauty_enabled(not self.cfg.beauty_enabled))
        self._refresh_beauty_pill()
        cs_lay.addWidget(self.btn_beauty_pill)

        self.btn_funny_reset = QPushButton("关闭搞怪")
        self.btn_funny_reset.setObjectName("RosePill")
        self.btn_funny_reset.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_funny_reset.clicked.connect(lambda: self._activate_funny_mode("none"))
        self.btn_funny_reset.setVisible(self.cfg.funny_mode != "none")
        cs_lay.addWidget(self.btn_funny_reset)

        self.sw_mirror = SwitchRow("镜像", checked=self.cfg.mirror, accent="#F59E0B")
        self.sw_mirror.toggled.connect(self._on_mirror_toggled)
        cs_lay.addWidget(self.sw_mirror)

        self.lbl_vcam_hint = QLabel("摄像头已关闭")
        self.lbl_vcam_hint.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.lbl_vcam_hint.setStyleSheet("color:#8B93A4; font-size:12px;")
        cs_lay.addWidget(self.lbl_vcam_hint, stretch=1)

        btn_raw = QPushButton("按住对比原片")
        btn_raw.setCursor(Qt.CursorShape.PointingHandCursor)
        btn_raw.pressed.connect(lambda: setattr(self.processor, "compare_raw", True))
        btn_raw.released.connect(lambda: setattr(self.processor, "compare_raw", False))
        cs_lay.addWidget(btn_raw)

        mon_col.addWidget(ctrl_strip)
        self.microphone = MicrophoneBar(self.cfg)
        self.microphone.settings_changed.connect(self._schedule_save)
        mon_col.addWidget(self.microphone)
        workspace.addLayout(mon_col, stretch=1)

        # Right Inspector Column (420px width for 5 studio modules)
        inspector = QVBoxLayout()
        inspector.setSpacing(12)

        self.nav_bar = SegmentedBar(
            [
                ("bg", "背景"),
                ("beauty", "AI 美颜"),
                ("funny", "搞怪特效"),
                ("af", "定格跟焦"),
                ("color", "调色"),
            ],
            active_key="beauty",
        )
        inspector.addWidget(self.nav_bar)

        self.stack = QStackedWidget()
        self.stack.setFixedWidth(420)
        self._page_map = {"bg": 0, "beauty": 1, "funny": 2, "af": 3, "color": 4}
        self.stack.addWidget(self._build_bg_page())
        self.stack.addWidget(self._build_beauty_page())
        self.stack.addWidget(self._build_funny_page())
        self.stack.addWidget(self._build_af_page())
        self.stack.addWidget(self._build_color_page())
        self.stack.setCurrentIndex(self._page_map["beauty"])
        self.nav_bar.changed.connect(lambda k: self.stack.setCurrentIndex(self._page_map[k]))
        inspector.addWidget(self.stack, stretch=1)

        workspace.addLayout(inspector, stretch=0)
        vbox.addLayout(workspace, stretch=1)

    # ── Inspector Page 1: Background Studio ──────────────────────────────────
    def _build_bg_page(self) -> QWidget:
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        body = QWidget()
        body.setObjectName("ScrollBody")
        lay = QVBoxLayout(body)
        lay.setContentsMargins(0, 2, 4, 8)
        lay.setSpacing(12)

        card_presets = QFrame()
        card_presets.setObjectName("DeckCard")
        cp_lay = QVBoxLayout(card_presets)
        cp_lay.setContentsMargins(16, 14, 16, 16)
        cp_lay.setSpacing(10)

        hdr = QLabel("场景切换")
        hdr.setStyleSheet("font-size:13.5px; font-weight:700; color:#F9FAFB;")
        cp_lay.addWidget(hdr)

        grid = QGridLayout()
        grid.setHorizontalSpacing(10)
        grid.setVerticalSpacing(10)

        tile_specs = [
            ("none", "", "原景直出", None, ("#232731", "#161920")),
            ("blur", "", "光学虚化", None, ("#334155", "#1E293B")),
            ("image", str(PRESETS_DIR / "studio_slate.jpg"), "极简灰蓝", str(PRESETS_DIR / "studio_slate.jpg"), None),
            ("image", str(PRESETS_DIR / "warm_lounge.jpg"), "暖光书房", str(PRESETS_DIR / "warm_lounge.jpg"), None),
            ("image", str(PRESETS_DIR / "cyber_studio.jpg"), "赛博演播", str(PRESETS_DIR / "cyber_studio.jpg"), None),
            ("color", "#00FF00", "绿幕抠像", None, ("#059669", "#10B981")),
        ]
        for i, (mode, payload, label, img_p, grad) in enumerate(tile_specs):
            tile = BackdropTile(title=label, image_path=img_p, gradient_colors=grad)
            tile.clicked.connect(lambda m=mode, pl=payload: self._activate_preset_tile(m, pl))
            self._tiles.append((mode, payload, tile))
            grid.addWidget(tile, i // 3, i % 3)

        cp_lay.addLayout(grid)
        self._sync_tile_selection()

        imp_row = QHBoxLayout()
        imp_row.setSpacing(8)
        btn_img = QPushButton("导入图片...")
        btn_img.clicked.connect(self._browse_image)
        btn_vid = QPushButton("动态视频...")
        btn_vid.clicked.connect(self._browse_video)
        btn_col = QPushButton("自选纯色...")
        btn_col.clicked.connect(self._pick_color)
        imp_row.addWidget(btn_img)
        imp_row.addWidget(btn_vid)
        imp_row.addWidget(btn_col)
        cp_lay.addLayout(imp_row)

        self.lbl_bg_file = QLabel(self._format_active_bg())
        self.lbl_bg_file.setStyleSheet("color:#8B93A4; font-size:11.5px;")
        cp_lay.addWidget(self.lbl_bg_file)
        lay.addWidget(card_presets)

        card_matte = QFrame()
        card_matte.setObjectName("DeckCard")
        cm_lay = QVBoxLayout(card_matte)
        cm_lay.setContentsMargins(16, 14, 16, 16)
        cm_lay.setSpacing(10)

        hdr2 = QLabel("抠像与景深精调")
        hdr2.setStyleSheet("font-size:13.5px; font-weight:700; color:#F9FAFB;")
        cm_lay.addWidget(hdr2)

        sl_blur = LabeledSlider("景深虚化半径", 5, 99, self.cfg.blur_strength, 45, lambda v: f"{v}")
        sl_blur.valueChanged.connect(lambda v: self._update_cfg("blur_strength", v))
        cm_lay.addWidget(sl_blur)

        sl_feather = LabeledSlider("发丝边缘羽化", 0, 6, self.cfg.edge_feather, 1, lambda v: f"{v} px")
        sl_feather.valueChanged.connect(lambda v: self._update_cfg("edge_feather", v))
        cm_lay.addWidget(sl_feather)

        sl_ds = LabeledSlider(
            "GPU 采样分辨率",
            25,
            50,
            int(round(self.cfg.rvm_downsample * 100)),
            35,
            lambda v: f"{v}%",
        )
        sl_ds.valueChanged.connect(lambda v: self._update_cfg("rvm_downsample", v / 100.0))
        cm_lay.addWidget(sl_ds)

        lay.addWidget(card_matte)
        lay.addStretch(1)
        scroll.setWidget(body)
        return scroll

    # ── Inspector Page 2: AI Portrait Beauty ─────────────────────────────────
    def _build_beauty_page(self) -> QWidget:
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        body = QWidget()
        body.setObjectName("ScrollBody")
        lay = QVBoxLayout(body)
        lay.setContentsMargins(0, 2, 4, 8)
        lay.setSpacing(12)

        # Master & Presets Card
        card_top = QFrame()
        card_top.setObjectName("DeckCard")
        ct_lay = QVBoxLayout(card_top)
        ct_lay.setContentsMargins(16, 14, 16, 14)
        ct_lay.setSpacing(11)

        self.sw_beauty_master = SwitchRow(
            "AI 人像美颜塑形",
            "基于 478 点 3D 面部网格精准分离皮肤，保留眉眼唇发丝锐度，不糊背景",
            checked=self.cfg.beauty_enabled,
            accent="#F59E0B",
        )
        self.sw_beauty_master.toggled.connect(self._set_beauty_enabled)
        ct_lay.addWidget(self.sw_beauty_master)

        self.beauty_preset_bar = SegmentedBar(
            [
                ("off", "归零"),
                ("natural", "自然裸妆"),
                ("hd_studio", "高清上镜"),
                ("goddess", "精致女神"),
            ],
            active_key=self.cfg.beauty_preset if self.cfg.beauty_preset in BEAUTY_PRESETS else "natural",
        )
        self.beauty_preset_bar.changed.connect(self._apply_beauty_preset)
        ct_lay.addWidget(self.beauty_preset_bar)
        lay.addWidget(card_top)

        # Skin & Complexion Card
        card_skin = QFrame()
        card_skin.setObjectName("DeckCard")
        cs_lay = QVBoxLayout(card_skin)
        cs_lay.setContentsMargins(16, 14, 16, 16)
        cs_lay.setSpacing(10)

        lbl_skin = QLabel("美肤与好气色")
        lbl_skin.setStyleSheet("font-size:13.5px; font-weight:700; color:#F9FAFB;")
        cs_lay.addWidget(lbl_skin)

        skin_specs = [
            ("beauty_smooth", "AI 面部磨皮（保留肌肤纹理）", 0, 100, self.cfg.beauty_smooth, 38),
            ("beauty_whiten", "冷白皮透亮美白", 0, 100, self.cfg.beauty_whiten, 22),
            ("beauty_rosy", "苹果肌腮红与自然唇色", 0, 100, self.cfg.beauty_rosy, 18),
        ]
        for key, title, mn, mx, cur, dft in skin_specs:
            sl = LabeledSlider(title, mn, mx, cur, dft, lambda v: f"{v}%")
            sl.valueChanged.connect(lambda v, k=key: self._on_beauty_slider_changed(k, v))
            self._beauty_sliders[key] = sl
            cs_lay.addWidget(sl)
        lay.addWidget(card_skin)

        # 3D Micro-Sculpting Card
        card_sculpt = QFrame()
        card_sculpt.setObjectName("DeckCard")
        csc_lay = QVBoxLayout(card_sculpt)
        csc_lay.setContentsMargins(16, 14, 16, 16)
        csc_lay.setSpacing(10)

        lbl_sculpt = QLabel("3D 骨相微整形")
        lbl_sculpt.setStyleSheet("font-size:13.5px; font-weight:700; color:#F9FAFB;")
        csc_lay.addWidget(lbl_sculpt)

        sculpt_specs = [
            ("beauty_slim_face", "自然 V 脸瘦下颌", 0, 100, self.cfg.beauty_slim_face, 25),
            ("beauty_big_eyes", "虹膜定位大眼 + 眼神光", 0, 100, self.cfg.beauty_big_eyes, 22),
            ("beauty_slim_nose", "精致鼻翼收窄", 0, 100, self.cfg.beauty_slim_nose, 12),
        ]
        for key, title, mn, mx, cur, dft in sculpt_specs:
            sl = LabeledSlider(title, mn, mx, cur, dft, lambda v: f"{v}%")
            sl.valueChanged.connect(lambda v, k=key: self._on_beauty_slider_changed(k, v))
            self._beauty_sliders[key] = sl
            csc_lay.addWidget(sl)

        lay.addWidget(card_sculpt)
        lay.addStretch(1)
        scroll.setWidget(body)
        return scroll

    # ── Inspector Page 3: Funny / Wacky AR Effects ───────────────────────────
    def _build_funny_page(self) -> QWidget:
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        body = QWidget()
        body.setObjectName("ScrollBody")
        lay = QVBoxLayout(body)
        lay.setContentsMargins(0, 2, 4, 8)
        lay.setSpacing(12)

        card_fx = QFrame()
        card_fx.setObjectName("DeckCard")
        cf_lay = QVBoxLayout(card_fx)
        cf_lay.setContentsMargins(16, 14, 16, 16)
        cf_lay.setSpacing(12)

        top_row = QHBoxLayout()
        hdr = QLabel("实时跟脸搞怪工坊")
        hdr.setStyleSheet("font-size:13.5px; font-weight:700; color:#F9FAFB;")
        btn_clear = QPushButton("一键还原正常")
        btn_clear.setCursor(Qt.CursorShape.PointingHandCursor)
        btn_clear.clicked.connect(lambda: self._activate_funny_mode("none"))
        top_row.addWidget(hdr)
        top_row.addStretch(1)
        top_row.addWidget(btn_clear)
        cf_lay.addLayout(top_row)

        sub = QLabel("前 6 款为 AI 3D 人脸锚定整蛊特效，张嘴/摇头/眨眼实时互动，且与虚拟背景完美叠加不穿帮。")
        sub.setWordWrap(True)
        sub.setStyleSheet("color:#8B93A4; font-size:11.5px;")
        cf_lay.addWidget(sub)

        grid = QGridLayout()
        grid.setHorizontalSpacing(10)
        grid.setVerticalSpacing(10)
        for i, (mode_key, label, grad) in enumerate(FUNNY_SPECS):
            tile = BackdropTile(title=label, gradient_colors=grad)
            tile.clicked.connect(lambda m=mode_key: self._activate_funny_mode(m))
            self._funny_tiles.append((mode_key, tile))
            grid.addWidget(tile, i // 3, i % 3)
        cf_lay.addLayout(grid)
        self._sync_funny_tiles()

        sl_int = LabeledSlider(
            "搞怪夸张程度",
            10,
            100,
            self.cfg.funny_intensity,
            65,
            lambda v: f"{v}%",
        )
        sl_int.valueChanged.connect(lambda v: self._update_cfg("funny_intensity", v))
        cf_lay.addWidget(sl_int)

        lay.addWidget(card_fx)
        lay.addStretch(1)
        scroll.setWidget(body)
        return scroll

    # ── Inspector Page 4: 1€ Auto-Framing (Head Tracking) ────────────────────
    def _build_af_page(self) -> QWidget:
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        body = QWidget()
        body.setObjectName("ScrollBody")
        lay = QVBoxLayout(body)
        lay.setContentsMargins(0, 2, 4, 8)
        lay.setSpacing(12)

        card = QFrame()
        card.setObjectName("DeckCard")
        c_lay = QVBoxLayout(card)
        c_lay.setContentsMargins(16, 14, 16, 16)
        c_lay.setSpacing(14)

        self.sw_af_master = SwitchRow(
            "三脚架驻留定格跟焦",
            "日常说话、转头、微动时画面 100% 锁定不动；仅当你大幅换位且头部停稳后，才平滑推镜一次并重新定格",
            checked=self.cfg.auto_frame_enabled,
            accent="#F59E0B",
        )
        self.sw_af_master.toggled.connect(self._set_autoframe)
        c_lay.addWidget(self.sw_af_master)

        sl_settle = LabeledSlider(
            "头部停稳触发延时（越长越不轻易动）",
            15,
            150,
            int(round(self.cfg.settle_delay * 100)),
            50,
            lambda v: f"{v / 100.0:.2f}s",
        )
        sl_settle.valueChanged.connect(lambda v: self._update_cfg("settle_delay", v / 100.0))
        c_lay.addWidget(sl_settle)

        sl_dz = LabeledSlider(
            "防晃静止安全区（区间内 0 像素绝对定格）",
            4,
            20,
            int(round(self.cfg.deadzone_size * 100)),
            10,
            lambda v: f"±{v}%",
        )
        sl_dz.valueChanged.connect(lambda v: self._update_cfg("deadzone_size", v / 100.0))
        c_lay.addWidget(sl_dz)

        self.sw_lead_room = SwitchRow(
            "3D 视线留白构图 (Lead-Room)",
            "重构图时在视线前方预留空间（默认关闭，防止左右看屏幕时触发聚焦）",
            checked=self.cfg.lead_room_enabled,
            accent="#F59E0B",
        )
        self.sw_lead_room.toggled.connect(lambda v: self._update_cfg("lead_room_enabled", v))
        c_lay.addWidget(self.sw_lead_room)

        sl_ratio = LabeledSlider(
            "人像景别比例（数值越大越特写）",
            20,
            55,
            int(round(self.cfg.target_face_ratio * 100)),
            36,
            lambda v: f"{v}%",
        )
        sl_ratio.valueChanged.connect(lambda v: self._update_cfg("target_face_ratio", v / 100.0))
        c_lay.addWidget(sl_ratio)

        sl_zoom = LabeledSlider(
            "最大数字变焦倍率",
            12,
            30,
            int(round(self.cfg.max_zoom * 10)),
            22,
            lambda v: f"{v / 10.0:.1f}x",
        )
        sl_zoom.valueChanged.connect(lambda v: self._update_cfg("max_zoom", v / 10.0))
        c_lay.addWidget(sl_zoom)

        sl_smooth = LabeledSlider(
            "单次运镜平滑速度（左慢稳 · 右轻快）",
            4,
            35,
            int(round(self.cfg.tracking_smoothness * 100)),
            16,
            lambda v: f"{v}",
        )
        sl_smooth.valueChanged.connect(lambda v: self._update_cfg("tracking_smoothness", v / 100.0))
        c_lay.addWidget(sl_smooth)

        self.sw_face_box = SwitchRow(
            "监看画面显示跟焦框与虹膜锚点",
            "仅在本地监视器绘制对焦框与关键点，绝不推送至虚拟摄像头",
            checked=self.cfg.show_face_box,
            accent="#F59E0B",
        )
        self.sw_face_box.toggled.connect(lambda v: self._update_cfg("show_face_box", v))
        c_lay.addWidget(self.sw_face_box)

        lay.addWidget(card)
        lay.addStretch(1)
        scroll.setWidget(body)
        return scroll

    # ── Inspector Page 5: Optical Color & Enhancement ────────────────────────
    def _build_color_page(self) -> QWidget:
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        body = QWidget()
        body.setObjectName("ScrollBody")
        lay = QVBoxLayout(body)
        lay.setContentsMargins(0, 2, 4, 8)
        lay.setSpacing(12)

        card = QFrame()
        card.setObjectName("DeckCard")
        c_lay = QVBoxLayout(card)
        c_lay.setContentsMargins(16, 14, 16, 16)
        c_lay.setSpacing(11)

        top_hdr = QHBoxLayout()
        lbl_h = QLabel("光学曝光与画质")
        lbl_h.setStyleSheet("font-size:13.5px; font-weight:700; color:#F9FAFB;")
        btn_rst = QPushButton("恢复默认")
        btn_rst.setCursor(Qt.CursorShape.PointingHandCursor)
        btn_rst.clicked.connect(self._reset_color)
        top_hdr.addWidget(lbl_h)
        top_hdr.addStretch(1)
        top_hdr.addWidget(btn_rst)
        c_lay.addLayout(top_hdr)

        self.sw_fps_lock = SwitchRow(
            "解除暗光 15 帧硬件锁（强制满帧 30 FPS）",
            "自动关闭摄像头固件低光慢门降帧（必要时锁定 1/32s 快门），配合下方柔光补光保持明亮丝滑",
            checked=self.cfg.lock_full_fps,
            accent="#10B981",
        )
        self.sw_fps_lock.toggled.connect(self._on_fps_lock_toggled)
        c_lay.addWidget(self.sw_fps_lock)

        self.sw_lowlight = SwitchRow(
            "暗光自适应柔光补光",
            "融合 LUT 暗部曲线提亮，低照度下提亮面庞且不放大暗部彩色噪点",
            checked=self.cfg.auto_low_light,
            accent="#F59E0B",
        )
        self.sw_lowlight.toggled.connect(lambda v: self._update_cfg("auto_low_light", v))
        c_lay.addWidget(self.sw_lowlight)

        specs = [
            ("brightness", "曝光补偿", -50, 50, self.cfg.brightness, 0, lambda v: f"{v:+d}"),
            ("contrast", "反差对比度", -50, 50, self.cfg.contrast, 0, lambda v: f"{v:+d}"),
            ("saturation", "色彩自然饱和度", -50, 50, self.cfg.saturation, 0, lambda v: f"{v:+d}"),
            ("temperature", "白平衡色温（左冷右暖）", -50, 50, self.cfg.temperature, 0, lambda v: f"{v:+d}"),
            ("skin_smooth", "全局画面降噪", 0, 100, self.cfg.skin_smooth, 0, lambda v: f"{v}%"),
            ("sharpness", "光学微距锐化", 0, 100, self.cfg.sharpness, 15, lambda v: f"{v}%"),
        ]
        for key, title, mn, mx, cur, dft, fmt in specs:
            sl = LabeledSlider(title, mn, mx, cur, dft, fmt)
            sl.valueChanged.connect(lambda v, k=key: self._update_cfg(k, v))
            self._enhancer_sliders[key] = sl
            c_lay.addWidget(sl)

        lay.addWidget(card)
        lay.addStretch(1)
        scroll.setWidget(body)
        return scroll

    # ── Actions & State Sync ─────────────────────────────────────────────────
    def _update_cfg(self, key: str, value) -> None:
        setattr(self.cfg, key, value)
        self._schedule_save()

    def _has_nonzero_beauty(self) -> bool:
        return any(
            getattr(self.cfg, k, 0) > 0
            for k in (
                "beauty_smooth",
                "beauty_whiten",
                "beauty_rosy",
                "beauty_slim_face",
                "beauty_big_eyes",
                "beauty_slim_nose",
            )
        )

    def _on_beauty_slider_changed(self, key: str, value: int) -> None:
        setattr(self.cfg, key, value)
        self.cfg.beauty_preset = "custom"
        if hasattr(self, "beauty_preset_bar"):
            self.beauty_preset_bar.set_active("custom")
        if value > 0 and not self.cfg.beauty_enabled:
            self._set_beauty_enabled(True, auto_restore=False)
        else:
            self._refresh_beauty_pill()
        self._schedule_save()

    def _apply_beauty_preset(self, preset_key: str) -> None:
        vals = BEAUTY_PRESETS.get(preset_key)
        if not vals:
            return
        self.cfg.beauty_preset = preset_key
        for k, v in vals.items():
            setattr(self.cfg, k, v)
            if k in self._beauty_sliders:
                self._beauty_sliders[k].slider.blockSignals(True)
                self._beauty_sliders[k].setValue(v)
                self._beauty_sliders[k].lbl_val.setText(f"{v}%")
                self._beauty_sliders[k].slider.blockSignals(False)
        if hasattr(self, "beauty_preset_bar"):
            self.beauty_preset_bar.set_active(preset_key)
        if preset_key == "off":
            self._set_beauty_enabled(False, auto_restore=False)
        else:
            self._set_beauty_enabled(True, auto_restore=False)

    def _refresh_beauty_pill(self) -> None:
        active = self.cfg.beauty_enabled and self._has_nonzero_beauty()
        if active:
            self.btn_beauty_pill.setText("AI 美颜：开启")
            self.btn_beauty_pill.setObjectName("AmberPill")
        else:
            self.btn_beauty_pill.setText("AI 美颜：关闭")
            self.btn_beauty_pill.setObjectName("")
        self.btn_beauty_pill.style().unpolish(self.btn_beauty_pill)
        self.btn_beauty_pill.style().polish(self.btn_beauty_pill)

    def _set_beauty_enabled(self, enabled: bool, auto_restore: bool = True) -> None:
        self.cfg.beauty_enabled = bool(enabled)
        if self.cfg.beauty_enabled and auto_restore and not self._has_nonzero_beauty():
            # Restore 'natural' preset automatically if user turns AI Beauty ON after previously zeroing sliders
            for k, v in BEAUTY_PRESETS["natural"].items():
                setattr(self.cfg, k, v)
                if k in self._beauty_sliders:
                    self._beauty_sliders[k].slider.blockSignals(True)
                    self._beauty_sliders[k].setValue(v)
                    self._beauty_sliders[k].lbl_val.setText(f"{v}%")
                    self._beauty_sliders[k].slider.blockSignals(False)
            self.cfg.beauty_preset = "natural"
            if hasattr(self, "beauty_preset_bar"):
                self.beauty_preset_bar.set_active("natural")
        self._refresh_beauty_pill()
        if hasattr(self, "sw_beauty_master"):
            self.sw_beauty_master.setChecked(self.cfg.beauty_enabled)
        self._schedule_save()

    def _sync_funny_tiles(self) -> None:
        for key, tile in self._funny_tiles:
            tile.set_selected(self.cfg.funny_mode == key)

    def _activate_funny_mode(self, mode_key: str) -> None:
        self.cfg.funny_mode = mode_key
        self._sync_funny_tiles()
        self.btn_funny_reset.setVisible(mode_key != "none")
        self._schedule_save()

    def _populate_cameras(self, initial: bool = False) -> None:
        self.combo_cam.blockSignals(True)
        self.combo_cam.clear()
        devs = list_physical_cameras()
        sel_row = 0
        for row, (idx, name, _dev) in enumerate(devs):
            self.combo_cam.addItem(name, idx)
            if idx == self.cfg.camera_index:
                sel_row = row
        if not devs:
            self.combo_cam.addItem("未检测到物理摄像头", 0)
        self.combo_cam.setCurrentIndex(sel_row)
        self.combo_cam.blockSignals(False)
        if not initial:
            self._on_camera_changed()

    def _on_camera_changed(self) -> None:
        idx = self.combo_cam.currentData()
        if idx is not None:
            self.cfg.camera_index = int(idx)
            self._schedule_save()
            if self._camera_enabled:
                self.camera.start_device(self.cfg.camera_index, self.cfg.width, self.cfg.height)
                self.processor.reset_temporal_states()

    def _on_res_changed(self) -> None:
        res = self.combo_res.currentData()
        if res is not None:
            self.cfg.width, self.cfg.height = int(res[0]), int(res[1])
            self._schedule_save()
            if self._camera_enabled:
                self.camera.start_device(self.cfg.camera_index, self.cfg.width, self.cfg.height)
                self.processor.reset_temporal_states()

    def _toggle_camera(self) -> None:
        if self._camera_enabled:
            self._stop_camera()
            return
        if self.processor.isRunning():
            self.preview.set_waiting_message("摄像头正在停止，请稍后重试")
            return
        self._camera_enabled = True
        self.btn_camera.setText("关闭摄像头")
        self.lbl_vcam_hint.setText("等待摄像头")
        self.lbl_vcam_hint.setToolTip("")
        self._last_vcam_hint = ""
        self.processor.mark_ui_frame_consumed()
        self.processor.reset_temporal_states()
        self.camera.start_device(self.cfg.camera_index, self.cfg.width, self.cfg.height)
        self.processor.start()
        self._sync_cam_waiting_hint()

    def _stop_camera(self) -> None:
        self._camera_enabled = False
        self.processor.stop()
        self.camera.stop()
        self.btn_camera.setText("开启摄像头")
        self.preview.clear_frame()
        self.lbl_vcam_hint.setText("摄像头已关闭")
        self.lbl_vcam_hint.setToolTip("")
        self.lbl_gpu_sub.setText("摄像头已关闭")
        self._last_gpu_sub = ""
        self._refresh_vcam_btn()

    def _refresh_vcam_btn(self, active: bool | None = None) -> None:
        if active is None:
            active = self.processor.vcam.active
        self.btn_vcam.setEnabled(self._camera_enabled)
        if not self._camera_enabled:
            text, style = "虚拟摄像头已关闭", "TallyOff"
        elif self.cfg.virtual_cam_enabled and active:
            text, style = "虚拟摄像头运行中", "TallyOn"
        elif self.cfg.virtual_cam_enabled:
            text, style = "虚拟摄像头等待画面", "TallyOff"
        else:
            text, style = "开启虚拟摄像头", "TallyOff"
        if self.btn_vcam.text() == text and self.btn_vcam.objectName() == style:
            return
        self.btn_vcam.setText(text)
        self.btn_vcam.setObjectName(style)
        self.btn_vcam.style().unpolish(self.btn_vcam)
        self.btn_vcam.style().polish(self.btn_vcam)

    def _on_toggle_vcam(self) -> None:
        if not self._camera_enabled:
            return
        self.cfg.virtual_cam_enabled = not self.cfg.virtual_cam_enabled
        self._refresh_vcam_btn()
        self._schedule_save()

    def toggle_vcam_external(self) -> None:
        self._on_toggle_vcam()

    def _refresh_af_pill(self) -> None:
        if self.cfg.auto_frame_enabled:
            self.btn_af_pill.setText("定格跟焦：开启")
            self.btn_af_pill.setObjectName("AmberPill")
        else:
            self.btn_af_pill.setText("定格跟焦：关闭")
            self.btn_af_pill.setObjectName("")
        self.btn_af_pill.style().unpolish(self.btn_af_pill)
        self.btn_af_pill.style().polish(self.btn_af_pill)

    def _set_autoframe(self, enabled: bool) -> None:
        self.cfg.auto_frame_enabled = bool(enabled)
        self._refresh_af_pill()
        if hasattr(self, "sw_af_master"):
            self.sw_af_master.setChecked(self.cfg.auto_frame_enabled)
        self._schedule_save()

    def toggle_autoframe_external(self) -> None:
        self._set_autoframe(not self.cfg.auto_frame_enabled)

    def _on_mirror_toggled(self, checked: bool) -> None:
        self.cfg.mirror = bool(checked)
        self.processor.request_mesh_reset()
        self._schedule_save()

    def _on_fps_lock_toggled(self, checked: bool) -> None:
        self.cfg.lock_full_fps = bool(checked)
        self.camera.apply_fps_lock(self.cfg.lock_full_fps)
        self._schedule_save()

    def _format_active_bg(self) -> str:
        m = self.cfg.bg_mode
        if m == "none":
            return "当前模式：原景直出（零抠图开销）"
        if m == "blur":
            return "当前模式：光学景深虚化"
        if m == "image":
            name = Path(self.cfg.bg_image_path).name if self.cfg.bg_image_path else "默认背景"
            return f"当前背景图：{name}"
        if m == "video":
            name = Path(self.cfg.bg_video_path).name if self.cfg.bg_video_path else "未选择"
            return f"当前动态背景：{name}"
        if m == "color":
            return f"当前纯色背景：{self.cfg.bg_color_hex.upper()}"
        return ""

    def _sync_tile_selection(self) -> None:
        for mode, payload, tile in self._tiles:
            matched = False
            if self.cfg.bg_mode == mode:
                if mode in ("none", "blur"):
                    matched = True
                elif mode == "image" and Path(self.cfg.bg_image_path) == Path(payload):
                    matched = True
                elif mode == "color" and self.cfg.bg_color_hex.upper() == payload.upper():
                    matched = True
            tile.set_selected(matched)

    def _activate_preset_tile(self, mode: str, payload: str) -> None:
        self.cfg.bg_mode = mode
        if mode == "image" and payload:
            self.cfg.bg_image_path = payload
        elif mode == "color" and payload:
            self.cfg.bg_color_hex = payload
        self._sync_tile_selection()
        self.lbl_bg_file.setText(self._format_active_bg())
        self._schedule_save()

    def _browse_image(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "选择自定义背景图", str(PRESETS_DIR), "Images (*.png *.jpg *.jpeg *.webp *.bmp)"
        )
        if path:
            self.cfg.bg_image_path = path
            self.cfg.bg_mode = "image"
            self._sync_tile_selection()
            self.lbl_bg_file.setText(self._format_active_bg())
            self._schedule_save()

    def _browse_video(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "选择动态视频背景", str(PRESETS_DIR), "Videos (*.mp4 *.mov *.avi *.mkv)"
        )
        if path:
            self.cfg.bg_video_path = path
            self.cfg.bg_mode = "video"
            self._sync_tile_selection()
            self.lbl_bg_file.setText(self._format_active_bg())
            self._schedule_save()

    def _pick_color(self) -> None:
        col = QColorDialog.getColor(QColor(self.cfg.bg_color_hex), self, "选择背景颜色")
        if col.isValid():
            self.cfg.bg_color_hex = col.name()
            self.cfg.bg_mode = "color"
            self._sync_tile_selection()
            self.lbl_bg_file.setText(self._format_active_bg())
            self._schedule_save()

    def _reset_color(self) -> None:
        defaults = {
            "brightness": 0,
            "contrast": 0,
            "saturation": 0,
            "temperature": 0,
            "skin_smooth": 0,
            "sharpness": 15,
        }
        self.sw_lowlight.setChecked(False)
        self.cfg.auto_low_light = False
        for k, val in defaults.items():
            setattr(self.cfg, k, val)
            if k in self._enhancer_sliders:
                self._enhancer_sliders[k].setValue(val)
        self._schedule_save()

    def _on_frame_ready(self, qimg: QImage, stats: dict) -> None:
        self.processor.mark_ui_frame_consumed()
        if not self._camera_enabled:
            return
        self.preview.update_frame(
            qimg,
            stats,
            compare_mode=self.processor.compare_raw,
            af_enabled=self.cfg.auto_frame_enabled,
        )
        gpu_sub = f"{self.camera.device_name}  ·  {stats['provider']}  ·  478-Pt FaceMesh"
        if gpu_sub != self._last_gpu_sub:
            self._last_gpu_sub = gpu_sub
            self.lbl_gpu_sub.setText(gpu_sub)

        vcam_hint = stats["vcam_status"]
        self._refresh_vcam_btn(active=stats["vcam_active"])
        if vcam_hint != self._last_vcam_hint:
            self._last_vcam_hint = vcam_hint
            self.lbl_vcam_hint.setText(vcam_hint)
            self.lbl_vcam_hint.setToolTip(vcam_hint)

    def showEvent(self, event: QShowEvent) -> None:
        self.processor.preview_visible = True
        super().showEvent(event)

    def hideEvent(self, event: QHideEvent) -> None:
        self.processor.preview_visible = False
        super().hideEvent(event)

    def changeEvent(self, event: QEvent) -> None:
        if event.type() == QEvent.Type.WindowStateChange:
            self.processor.preview_visible = not self.isMinimized()
        super().changeEvent(event)

    def request_quit(self) -> None:
        self._force_quit = True
        self.close()

    def _run_silent_update_check(self) -> None:
        if not self._force_quit:
            self._bg_update_worker = UpdateCheckWorker()
            self._bg_update_worker.finished_ok.connect(self._on_silent_update_result)
            self._bg_update_worker.start()

    def _on_silent_update_result(self, info: ReleaseInfo) -> None:
        self._cached_release = info
        if info.has_update:
            self.btn_update.setText(f"⬆ 新版本 {info.tag_name}")
            self.btn_update.setObjectName("AmberPill")
            self.btn_update.style().unpolish(self.btn_update)
            self.btn_update.style().polish(self.btn_update)

    def open_update_dialog(self) -> None:
        from PySide6.QtWidgets import QApplication
        self.showNormal()
        self.activateWindow()
        dlg = UpdateDialog(cached_info=self._cached_release, parent=self)
        dlg.upgrade_ready_to_restart.connect(lambda: (self.request_quit(), QApplication.instance().quit()))
        dlg.exec()

    def open_usage_guide(self) -> None:
        dlg = UsageGuideDialog(vcam_active=bool(self.processor.vcam.active), parent=self)
        dlg.exec()

    def closeEvent(self, event: QCloseEvent) -> None:
        self.microphone.stop()
        self._stop_camera()
        if not self._force_quit:
            event.ignore()
            self.hide()
            return
        self._save_timer.stop()
        self._cam_watch.stop()
        self.cfg.save()
        self.processor.wait()
        event.accept()
