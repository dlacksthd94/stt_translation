# overlay.py
from __future__ import annotations

import os
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Optional

from PySide6.QtCore import Qt, QPoint, QThread, Signal, QSize
from PySide6.QtGui import QColor, QFont, QAction, QCursor
from PySide6.QtWidgets import (
    QApplication,
    QWidget,
    QLabel,
    QVBoxLayout,
    QSizeGrip,
    QMenu,
    QDialog,
    QFormLayout,
    QSpinBox,
    QPushButton,
    QColorDialog,
    QComboBox,
    QHBoxLayout,
    QMessageBox,
)

# 로컬 모듈들 (앞서 만든 것들)
from audio_capture import AudioCapture, CaptureConfig
from google_stt import GoogleSTT, STTConfig, f32_block_to_int16le_mono_bytes
from google_translation import GoogleTranslator, TranslationConfig


# =========================
# Settings dataclass
# =========================
@dataclass
class OverlaySettings:
    width: int = 900
    height: int = 220

    bg_color: QColor = field(default_factory=lambda: QColor(0, 0, 0, 170))     # 반투명 검정
    text_color: QColor = field(default_factory=lambda: QColor(255, 255, 255, 235))

    font_family: str = "Segoe UI"
    font_size: int = 18


# =========================
# Settings Dialog
# =========================
class OverlaySettingsDialog(QDialog):
    def __init__(self, parent: QWidget, settings: OverlaySettings):
        super().__init__(parent)
        self.setWindowTitle("Overlay Settings")
        self.settings = settings

        layout = QFormLayout(self)

        self.w_spin = QSpinBox()
        self.w_spin.setRange(200, 3840)
        self.w_spin.setValue(settings.width)

        self.h_spin = QSpinBox()
        self.h_spin.setRange(80, 2160)
        self.h_spin.setValue(settings.height)

        self.font_size_spin = QSpinBox()
        self.font_size_spin.setRange(8, 96)
        self.font_size_spin.setValue(settings.font_size)

        self.font_combo = QComboBox()
        # Qt가 등록한 폰트 목록 (OS에 따라 다름)
        from PySide6.QtGui import QFontDatabase
        families = QFontDatabase.families()
        self.font_combo.addItems(families)
        # 현재 값 선택(없으면 첫 항목)
        idx = self.font_combo.findText(settings.font_family)
        if idx >= 0:
            self.font_combo.setCurrentIndex(idx)

        self.bg_btn = QPushButton("Choose…")
        self.bg_preview = QLabel()
        self.bg_preview.setFixedSize(QSize(60, 20))

        self.fg_btn = QPushButton("Choose…")
        self.fg_preview = QLabel()
        self.fg_preview.setFixedSize(QSize(60, 20))

        self._update_color_preview(self.bg_preview, settings.bg_color)
        self._update_color_preview(self.fg_preview, settings.text_color)

        self.bg_btn.clicked.connect(self._pick_bg)
        self.fg_btn.clicked.connect(self._pick_fg)

        layout.addRow("Width", self.w_spin)
        layout.addRow("Height", self.h_spin)

        layout.addRow("Font family", self.font_combo)
        layout.addRow("Font size", self.font_size_spin)

        bg_row = QHBoxLayout()
        bg_row.addWidget(self.bg_btn)
        bg_row.addWidget(self.bg_preview)
        bg_wrap = QWidget()
        bg_wrap.setLayout(bg_row)
        layout.addRow("Background", bg_wrap)

        fg_row = QHBoxLayout()
        fg_row.addWidget(self.fg_btn)
        fg_row.addWidget(self.fg_preview)
        fg_wrap = QWidget()
        fg_wrap.setLayout(fg_row)
        layout.addRow("Text color", fg_wrap)

        btn_row = QHBoxLayout()
        self.ok_btn = QPushButton("OK")
        self.cancel_btn = QPushButton("Cancel")
        btn_row.addStretch(1)
        btn_row.addWidget(self.ok_btn)
        btn_row.addWidget(self.cancel_btn)
        btn_wrap = QWidget()
        btn_wrap.setLayout(btn_row)
        layout.addRow("", btn_wrap)

        self.ok_btn.clicked.connect(self.accept)
        self.cancel_btn.clicked.connect(self.reject)

    def _update_color_preview(self, label: QLabel, color: QColor):
        label.setStyleSheet(
            f"background-color: rgba({color.red()},{color.green()},{color.blue()},{color.alpha()});"
            "border: 1px solid rgba(255,255,255,90);"
        )

    def _pick_bg(self):
        c = QColorDialog.getColor(self.settings.bg_color, self, "Pick background color", QColorDialog.ShowAlphaChannel)
        if c.isValid():
            self.settings.bg_color = c
            self._update_color_preview(self.bg_preview, c)

    def _pick_fg(self):
        c = QColorDialog.getColor(self.settings.text_color, self, "Pick text color", QColorDialog.ShowAlphaChannel)
        if c.isValid():
            self.settings.text_color = c
            self._update_color_preview(self.fg_preview, c)

    def apply_to_settings(self):
        self.settings.width = int(self.w_spin.value())
        self.settings.height = int(self.h_spin.value())
        self.settings.font_family = self.font_combo.currentText()
        self.settings.font_size = int(self.font_size_spin.value())


# =========================
# Overlay Window
# =========================
class SubtitleOverlay(QWidget):
    def __init__(self, settings: Optional[OverlaySettings] = None):
        super().__init__()
        self.settings = settings or OverlaySettings()

        # window flags: frameless + always on top + tool(작업표시줄 최소화)
        self.setWindowFlags(
            Qt.FramelessWindowHint | Qt.WindowStaysOnTopHint | Qt.Tool
        )
        self.setAttribute(Qt.WA_TranslucentBackground, True)

        self._dragging = False
        self._drag_offset = QPoint(0, 0)

        self._final_lines = deque(maxlen=6)  # 최대 6줄
        self._interim_line = ""

        # UI
        self.label = QLabel("")
        self.label.setAlignment(Qt.AlignLeft | Qt.AlignVCenter)
        self.label.setWordWrap(True)
        self.label.setTextInteractionFlags(Qt.TextSelectableByMouse)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(18, 14, 18, 14)
        layout.addWidget(self.label)

        # Resize grip (우하단)
        self.size_grip = QSizeGrip(self)
        self.size_grip.setFixedSize(16, 16)

        self.resize(self.settings.width, self.settings.height)
        self._apply_settings()

        # 시작 위치(대충 오른쪽 아래 근처)
        screen = QApplication.primaryScreen().availableGeometry()
        self.move(screen.x() + screen.width() - self.width() - 40, screen.y() + screen.height() - self.height() - 80)

    # ---- public API ----
    def add_final_line(self, line: str):
        line = (line or "").strip()
        if not line:
            return
        self._final_lines.append(line)
        self._interim_line = ""
        self._render()

    def set_interim_line(self, line: str):
        line = (line or "").strip()
        self._interim_line = line
        self._render()

    def clear(self):
        self._final_lines.clear()
        self._interim_line = ""
        self._render()

    # ---- internals ----
    def _apply_settings(self):
        f = QFont(self.settings.font_family, self.settings.font_size)
        self.label.setFont(f)
        self.label.setStyleSheet(
            f"color: rgba({self.settings.text_color.red()},{self.settings.text_color.green()},{self.settings.text_color.blue()},{self.settings.text_color.alpha()});"
            "background: transparent;"
        )
        self.resize(self.settings.width, self.settings.height)
        self._render()
        self.update()

    def _render(self):
        lines = list(self._final_lines)
        # interim은 마지막 줄로만 표시 (max 6줄 규칙 유지)
        if self._interim_line:
            # 마지막 줄만 interim으로 사용
            if len(lines) >= 6:
                lines[-1] = f"… {self._interim_line}"
            else:
                lines.append(f"… {self._interim_line}")
        self.label.setText("\n".join(lines))

    # ---- QWidget overrides ----
    def resizeEvent(self, event):
        super().resizeEvent(event)
        # QSizeGrip을 우하단에 배치
        self.size_grip.move(self.width() - self.size_grip.width() - 2, self.height() - self.size_grip.height() - 2)

    def paintEvent(self, event):
        # 반투명 배경 직접 그리기
        from PySide6.QtGui import QPainter
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)
        p.setPen(Qt.NoPen)
        p.setBrush(self.settings.bg_color)
        radius = 14
        p.drawRoundedRect(self.rect(), radius, radius)

    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton:
            self._dragging = True
            self._drag_offset = event.globalPosition().toPoint() - self.frameGeometry().topLeft()
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        if self._dragging:
            self.move(event.globalPosition().toPoint() - self._drag_offset)
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.LeftButton and self._dragging:
            self._dragging = False
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def contextMenuEvent(self, event):
        menu = QMenu(self)

        act_settings = QAction("Settings…", self)
        act_clear = QAction("Clear", self)
        act_quit = QAction("Quit", self)

        menu.addAction(act_settings)
        menu.addAction(act_clear)
        menu.addSeparator()
        menu.addAction(act_quit)

        act_settings.triggered.connect(self._open_settings)
        act_clear.triggered.connect(self.clear)
        act_quit.triggered.connect(QApplication.instance().quit)

        menu.exec(QCursor.pos())

    def _open_settings(self):
        dlg = OverlaySettingsDialog(self, self.settings)
        if dlg.exec() == QDialog.Accepted:
            dlg.apply_to_settings()
            self._apply_settings()


# =========================
# Worker Thread: Streaming STT -> Translate
# =========================
class STTTranslateWorker(QThread):
    interim = Signal(str)  # overlay.set_interim_line
    final = Signal(str)    # overlay.add_final_line
    error = Signal(str)

    def __init__(self, project_id: str, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.project_id = project_id
        self._stop = False

        # 실시간 설정(환경변수로 쉽게 조절)
        self.stt_location = os.getenv("GOOGLE_CLOUD_LOCATION", "us")
        self.stt_model = os.getenv("GOOGLE_CLOUD_STT_MODEL", "chirp_3")
        self.test_seconds = float(os.getenv("STT_TEST_SECONDS", "0"))  # 0이면 무제한

        self.interim_throttle = float(os.getenv("INTERIM_THROTTLE_SEC", "0.35"))

        # 번역 설정
        self.tr_location = os.getenv("GOOGLE_CLOUD_TRANSLATE_LOCATION", "global")
        self.tr_endpoint = os.getenv("GOOGLE_CLOUD_TRANSLATE_ENDPOINT", "global")  # global/us/eu
        self.tr_model = os.getenv("GOOGLE_CLOUD_TRANSLATE_MODEL", "general/nmt")

    def stop(self):
        self._stop = True

    def run(self):
        try:
            # 오디오 캡처
            cap_cfg = CaptureConfig(samplerate=48000, channels=2, block_frames=2048)
            cap = AudioCapture(config=cap_cfg)

            # STT
            stt_cfg = STTConfig(
                project_id=self.project_id,
                location=self.stt_location,
                language_codes=("ko-KR",),
                model=self.stt_model,
                sample_rate_hz=cap_cfg.samplerate,
                audio_channel_count=1,
                interim_results=True,
            )
            stt = GoogleSTT(stt_cfg)

            # Translate
            tr_cfg = TranslationConfig(
                project_id=self.project_id,
                location=self.tr_location,
                source_language="ko",
                target_language="en",
                model=self.tr_model,        # best built-in: general/nmt
                endpoint=self.tr_endpoint,  # global/us/eu
            )
            translator = GoogleTranslator(tr_cfg)

            # 오디오 스트림 생성
            def audio_bytes_stream():
                if self.test_seconds and self.test_seconds > 0:
                    for block in cap.blocks(seconds=self.test_seconds):
                        if self._stop:
                            break
                        yield f32_block_to_int16le_mono_bytes(block)
                else:
                    for block in cap.blocks(seconds=None):
                        if self._stop:
                            break
                        yield f32_block_to_int16le_mono_bytes(block)

            last_interim_at = 0.0
            last_interim_ko = ""

            for r in stt.stream_recognize(audio_bytes_stream()):
                if self._stop:
                    break

                ko = (r.text or "").strip()
                if not ko:
                    continue

                if r.is_final:
                    en = translator.translate_text(ko)
                    line = f"{ko}  →  {en}"
                    self.final.emit(line)
                    last_interim_ko = ""
                    last_interim_at = 0.0
                else:
                    now = time.time()
                    if ko == last_interim_ko:
                        continue
                    if (now - last_interim_at) < self.interim_throttle:
                        continue

                    last_interim_ko = ko
                    last_interim_at = now
                    en = translator.translate_text(ko)
                    self.interim.emit(f"{ko}  →  {en}")

        except Exception as e:
            self.error.emit(str(e))


# =========================
# __main__ test
# =========================
if __name__ == "__main__":
    """
    실행:
      set GOOGLE_CLOUD_PROJECT=your-project-id
      set GOOGLE_CLOUD_LOCATION=us
      set GOOGLE_CLOUD_STT_MODEL=chirp_3
      (선택) set GOOGLE_CLOUD_TRANSLATE_ENDPOINT=us   # 번역 엔드포인트 us/eu/global
      python overlay.py

    사용:
      - 드래그: 왼쪽 버튼으로 창 드래그
      - 리사이즈: 오른쪽 아래 점(그립) 드래그
      - 우클릭: Settings / Clear / Quit
    """
    project_id = os.getenv("GOOGLE_CLOUD_PROJECT")
    if not project_id:
        raise RuntimeError(
            "환경변수 GOOGLE_CLOUD_PROJECT가 없습니다.\n"
            "예) Windows: set GOOGLE_CLOUD_PROJECT=your-project-id"
        )

    app = QApplication([])

    overlay = SubtitleOverlay()
    overlay.show()

    worker = STTTranslateWorker(project_id)
    worker.interim.connect(overlay.set_interim_line)
    worker.final.connect(overlay.add_final_line)

    def on_error(msg: str):
        QMessageBox.critical(overlay, "Worker error", msg)

    worker.error.connect(on_error)

    # 창 닫힐 때 worker 중지
    def on_about_to_quit():
        worker.stop()
        worker.wait(1500)

    app.aboutToQuit.connect(on_about_to_quit)

    worker.start()
    app.exec()
