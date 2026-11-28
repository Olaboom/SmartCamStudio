"""Optical Studio Monitor Viewfinder Canvas with Tally, Effect Badges & Corner Reticles."""
from __future__ import annotations

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QFont, QImage, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import QSizePolicy, QWidget

FUNNY_LABELS = {
    "big_head": "搞怪 · 大头萌娃",
    "alien": "搞怪 · 外星大眼",
    "clown_nose": "搞怪 · 小丑红鼻",
    "wide_mouth": "搞怪 · 裂口大嘴",
    "pinch_face": "搞怪 · 柠檬酸脸",
    "swirl": "搞怪 · 旋涡扭曲",
    "wave_mirror": "搞怪 · 哈哈魔镜",
    "toon_pop": "搞怪 · 漫画波普",
}


class PreviewWidget(QWidget):
    """Cinema monitor canvas with live ON-AIR tally, optical focus brackets, and crisp telemetry."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setMinimumSize(620, 380)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self._image: QImage | None = None
        self._stats: dict = {}
        self._compare_mode: bool = False
        self._af_enabled: bool = True
        self._waiting_msg: str = "摄像头已关闭"

    def clear_frame(self) -> None:
        self._image = None
        self._stats = {}
        self._compare_mode = False
        self._waiting_msg = "摄像头已关闭"
        self.update()

    def set_waiting_message(self, msg: str) -> None:
        if msg != self._waiting_msg:
            self._waiting_msg = msg
            if self._image is None:
                self.update()

    def update_frame(
        self,
        image: QImage,
        stats: dict,
        compare_mode: bool = False,
        af_enabled: bool = True,
    ) -> None:
        self._image = image
        self._stats = stats
        self._compare_mode = compare_mode
        self._af_enabled = af_enabled
        self.update()

    def _draw_focus_brackets(self, painter: QPainter, vrect: QRectF, active: bool) -> None:
        margin = 22.0
        arm = 18.0
        r = vrect.adjusted(margin, margin, -margin, -margin)
        if r.width() < 80 or r.height() < 60:
            return
        col = QColor(245, 158, 11, 165) if active else QColor(255, 255, 255, 45)
        painter.setPen(QPen(col, 1.8, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))

        corners = [
            (r.topLeft(), 1, 1),
            (r.topRight(), -1, 1),
            (r.bottomLeft(), 1, -1),
            (r.bottomRight(), -1, -1),
        ]
        for pt, dx, dy in corners:
            painter.drawLine(pt, QPointF(pt.x() + dx * arm, pt.y()))
            painter.drawLine(pt, QPointF(pt.x(), pt.y() + dy * arm))

    def paintEvent(self, _event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)

        outer = QRectF(self.rect()).adjusted(2, 2, -2, -2)
        clip = QPainterPath()
        clip.addRoundedRect(outer, 14, 14)
        painter.fillPath(clip, QColor("#08090C"))
        painter.setClipPath(clip)

        vrect = outer
        if self._image is not None and not self._image.isNull():
            iw, ih = self._image.width(), self._image.height()
            scale = min(outer.width() / max(iw, 1), outer.height() / max(ih, 1))
            dw, dh = iw * scale, ih * scale
            dx = outer.x() + (outer.width() - dw) * 0.5
            dy = outer.y() + (outer.height() - dh) * 0.5
            vrect = QRectF(dx, dy, dw, dh)
            painter.drawImage(vrect, self._image)
            self._draw_focus_brackets(painter, vrect, active=self._af_enabled)
        else:
            painter.setPen(QColor("#FBBF24") if "未就绪" in self._waiting_msg else QColor("#8B93A4"))
            painter.setFont(QFont("Microsoft YaHei UI", 10.5))
            painter.drawText(
                outer.adjusted(40, 0, -40, 0),
                Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap,
                self._waiting_msg,
            )

        # Top-Left Tally Badge (ON AIR / STANDBY)
        vcam_on = bool(self._stats.get("vcam_active", False))
        tally_text = "ON AIR · OBS Virtual Camera" if vcam_on else "STANDBY"
        f_badge = QFont("Segoe UI", 9)
        f_badge.setBold(True)
        painter.setFont(f_badge)
        fm = painter.fontMetrics()
        tw = fm.horizontalAdvance(tally_text) + 34
        tally_rect = QRectF(outer.x() + 16, outer.y() + 16, tw, 28)

        painter.setPen(QPen(QColor(255, 255, 255, 28), 1.0))
        painter.setBrush(QColor(14, 16, 20, 205))
        painter.drawRoundedRect(tally_rect, 14, 14)

        dot_col = QColor("#10B981") if vcam_on else QColor("#6B7280")
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(dot_col)
        painter.drawEllipse(QRectF(tally_rect.x() + 11, tally_rect.y() + 9.5, 9, 9))

        painter.setPen(QColor("#F3F4F6") if vcam_on else QColor("#9CA3AF"))
        painter.drawText(
            tally_rect.adjusted(24, 0, -8, 0),
            Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft,
            tally_text,
        )

        # Active Funny Mode Pill next to Tally Badge
        funny_mode = self._stats.get("funny_mode", "none")
        if funny_mode in FUNNY_LABELS and not self._compare_mode:
            ftxt = FUNNY_LABELS[funny_mode]
            f_cn = QFont("Microsoft YaHei UI", 8)
            f_cn.setBold(True)
            painter.setFont(f_cn)
            fw = painter.fontMetrics().horizontalAdvance(ftxt) + 22
            f_rect = QRectF(tally_rect.right() + 8, outer.y() + 16, fw, 28)
            painter.setPen(QPen(QColor("#EC4899"), 1.0))
            painter.setBrush(QColor(80, 20, 52, 210))
            painter.drawRoundedRect(f_rect, 14, 14)
            painter.setPen(QColor("#FBCFE8"))
            painter.drawText(f_rect, Qt.AlignmentFlag.AlignCenter, ftxt)

        # Top-Right Optical Telemetry Pill
        if self._stats:
            fps = self._stats.get("fps", 0.0)
            ms = self._stats.get("proc_ms", 0.0)
            zoom = self._stats.get("zoom", 1.0)
            af_state = self._stats.get("af_state", "locked")
            if not self._af_enabled:
                af_str = "AF OFF"
            elif af_state == "reframing":
                af_str = f"对焦中 {zoom:.2f}x"
            elif af_state == "settling":
                af_str = f"待稳 {zoom:.2f}x"
            else:
                af_str = f"定格 {zoom:.2f}x"
            b_str = " · 美颜" if self._stats.get("beauty_on", False) else ""
            tele = f"{fps:.0f} FPS   {ms:.1f}ms   {af_str}{b_str}"
            f_mono = QFont("Consolas", 9)
            f_mono.setBold(True)
            painter.setFont(f_mono)
            mw = painter.fontMetrics().horizontalAdvance(tele) + 26
            t_rect = QRectF(outer.right() - mw - 16, outer.y() + 16, mw, 28)
            painter.setPen(QPen(QColor(255, 255, 255, 25), 1.0))
            painter.setBrush(QColor(14, 16, 20, 205))
            painter.drawRoundedRect(t_rect, 14, 14)
            painter.setPen(QColor("#E5E7EB"))
            painter.drawText(t_rect, Qt.AlignmentFlag.AlignCenter, tele)

        # Compare Raw Banner
        if self._compare_mode:
            c_rect = QRectF(outer.center().x() - 72, outer.bottom() - 46, 144, 30)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(245, 158, 11, 230))
            painter.drawRoundedRect(c_rect, 15, 15)
            painter.setPen(QColor("#0E1013"))
            painter.setFont(f_badge)
            painter.drawText(c_rect, Qt.AlignmentFlag.AlignCenter, "RAW · 原画面对比")

        # Warning Overlay if camera shutter is closed / all-black stream
        cam_warn = self._stats.get("cam_warning", "")
        if cam_warn:
            w_rect = QRectF(outer.center().x() - 240, outer.bottom() - 54, 480, 36)
            painter.setPen(QPen(QColor("#F59E0B"), 1.2))
            painter.setBrush(QColor(18, 20, 24, 230))
            painter.drawRoundedRect(w_rect, 10, 10)
            f_warn = QFont("Microsoft YaHei UI", 9)
            f_warn.setBold(True)
            painter.setFont(f_warn)
            painter.setPen(QColor("#FBBF24"))
            painter.drawText(w_rect, Qt.AlignmentFlag.AlignCenter, cam_warn)

        painter.setClipping(False)
        border_color = QColor("#10B981") if vcam_on else QColor("#262A33")
        painter.setPen(QPen(border_color, 1.5 if vcam_on else 1.2))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawRoundedRect(outer, 14, 14)
