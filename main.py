# main.py
from __future__ import annotations

import argparse
import os
import sys
import time
from collections import deque
from typing import Optional

from PySide6.QtCore import QThread, Signal
from PySide6.QtGui import QColor
from PySide6.QtWidgets import QApplication, QMessageBox

from audio_capture import AudioCapture, CaptureConfig
from google_stt import GoogleSTT, STTConfig, f32_block_to_int16le_mono_bytes
from google_translation import GoogleTranslator, TranslationConfig
from overlay import SubtitleOverlay, OverlaySettings


# -------------------------
# Parsing helpers
# -------------------------
def parse_rgba(s: str) -> QColor:
    """
    Accept:
      - "r,g,b" or "r,g,b,a"
      - "#RRGGBB" or "#RRGGBBAA"
    """
    s = (s or "").strip()
    if not s:
        raise ValueError("Empty color string")

    if s.startswith("#"):
        hexv = s[1:]
        if len(hexv) == 6:
            r = int(hexv[0:2], 16)
            g = int(hexv[2:4], 16)
            b = int(hexv[4:6], 16)
            return QColor(r, g, b, 255)
        if len(hexv) == 8:
            r = int(hexv[0:2], 16)
            g = int(hexv[2:4], 16)
            b = int(hexv[4:6], 16)
            a = int(hexv[6:8], 16)
            return QColor(r, g, b, a)
        raise ValueError(f"Invalid hex color: {s}")

    parts = [p.strip() for p in s.split(",")]
    if len(parts) not in (3, 4):
        raise ValueError(f"Invalid color format: {s} (expected r,g,b[,a] or #RRGGBB[AA])")
    r = int(parts[0])
    g = int(parts[1])
    b = int(parts[2])
    a = int(parts[3]) if len(parts) == 4 else 255
    return QColor(r, g, b, a)


def clamp_max_lines(n: int) -> int:
    return max(1, min(6, n))  # 요구사항: 최대 6줄


# -------------------------
# Worker thread
# -------------------------
class STTTranslateWorker(QThread):
    interim = Signal(str)   # overlay.set_interim_line
    final = Signal(str)     # overlay.add_final_line
    error = Signal(str)

    def __init__(
        self,
        project_id: str,
        stt_location: str,
        stt_model: str,
        translate_location: str,
        translate_endpoint: str,
        translate_model: str,
        seconds: float,
        interim_throttle_sec: float,
        enable_interim: bool,
        display_mode: str,   # "both" | "translation"
        parent=None,
    ):
        super().__init__(parent)
        self._stop = False

        self.project_id = project_id
        self.stt_location = stt_location
        self.stt_model = stt_model

        self.translate_location = translate_location
        self.translate_endpoint = translate_endpoint
        self.translate_model = translate_model

        self.seconds = seconds
        self.interim_throttle_sec = interim_throttle_sec

        self.enable_interim = enable_interim
        self.display_mode = display_mode

    def stop(self):
        self._stop = True

    def _format_line(self, ko: str, en: str) -> str:
        if self.display_mode == "translation":
            return en
        # default: both
        return f"{ko}  →  {en}"

    def run(self):
        try:
            cap_cfg = CaptureConfig(samplerate=48000, channels=2, block_frames=2048)
            cap = AudioCapture(config=cap_cfg)

            stt_cfg = STTConfig(
                project_id=self.project_id,
                location=self.stt_location,
                language_codes=("ko-KR",),
                model=self.stt_model,
                sample_rate_hz=cap_cfg.samplerate,
                audio_channel_count=1,   # mono로 변환해서 보냄
                interim_results=True,    # interim 요청은 하되, 출력은 enable_interim로 제어
            )
            stt = GoogleSTT(stt_cfg)

            tr_cfg = TranslationConfig(
                project_id=self.project_id,
                location=self.translate_location,
                source_language="ko",
                target_language="en",
                model=self.translate_model,          # best built-in: general/nmt
                endpoint=self.translate_endpoint,    # global/us/eu
            )
            translator = GoogleTranslator(tr_cfg)

            def audio_bytes_stream():
                if self.seconds and self.seconds > 0:
                    for block in cap.blocks(seconds=self.seconds):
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
                    self.final.emit(self._format_line(ko, en))
                    last_interim_ko = ""
                    last_interim_at = 0.0

                else:
                    if not self.enable_interim:
                        continue

                    now = time.time()
                    if ko == last_interim_ko:
                        continue
                    if (now - last_interim_at) < self.interim_throttle_sec:
                        continue

                    last_interim_ko = ko
                    last_interim_at = now
                    en = translator.translate_text(ko)
                    self.interim.emit(self._format_line(ko, en))

        except Exception as e:
            self.error.emit(str(e))


# -------------------------
# Main
# -------------------------
def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Loopback audio -> Google STT(V2 streaming) -> Translate -> Overlay"
    )

    # Google Cloud
    p.add_argument("--project", default=os.getenv("GOOGLE_CLOUD_PROJECT", ""), help="Google Cloud project id")
    p.add_argument("--stt-location", default=os.getenv("GOOGLE_CLOUD_LOCATION", "us"),
                   help='STT location: e.g. "us", "global", "asia-northeast1"')
    p.add_argument("--stt-model", default=os.getenv("GOOGLE_CLOUD_STT_MODEL", "chirp_3"),
                   help='STT model: e.g. "chirp_3" (needs non-global), or "short" (works in global)')

    p.add_argument("--tr-location", default=os.getenv("GOOGLE_CLOUD_TRANSLATE_LOCATION", "global"),
                   help='Translation resource location (often "global")')
    p.add_argument("--tr-endpoint", default=os.getenv("GOOGLE_CLOUD_TRANSLATE_ENDPOINT", "global"),
                   choices=["global", "us", "eu"],
                   help='Translation API endpoint: global/us/eu')
    p.add_argument("--tr-model", default=os.getenv("GOOGLE_CLOUD_TRANSLATE_MODEL", "general/nmt"),
                   help='Translation model: "general/nmt" (recommended built-in)')

    # Overlay appearance
    p.add_argument("--width", type=int, default=1400)
    p.add_argument("--height", type=int, default=400)
    p.add_argument("--bg", default="0,0,0,170", help='Background color: "r,g,b,a" or "#RRGGBBAA"')
    p.add_argument("--fg", default="255,255,255,235", help='Text color: "r,g,b,a" or "#RRGGBBAA"')
    p.add_argument("--font", default="Segoe UI", help="Font family")
    p.add_argument("--font-size", type=int, default=30)

    # Display behavior
    p.add_argument("--max-lines", type=int, default=3, help="Max lines to display (capped at 6)")
    p.add_argument("--interim-throttle", type=float, default=0.35,
                   help="Throttle seconds for interim translation updates")

    # ✅ 신규: interim 출력 여부
    p.add_argument("--interim", action=argparse.BooleanOptionalAction, default=False,
                   help="Show interim results (use --no-interim to disable)")

    # ✅ 신규: 표시 모드 (STT까지/번역만)
    p.add_argument("--display", choices=["both", "translation"], default="translation",
                   help='Overlay display: "both"=KO→EN, "translation"=EN only')

    # Run duration
    p.add_argument("--seconds", type=float, default=0.0,
                   help="0 = run forever, otherwise stop capturing after N seconds")

    return p


def main(argv: list[str]) -> int:
    args = build_arg_parser().parse_args(argv)

    if not args.project:
        print("ERROR: --project is required (or set GOOGLE_CLOUD_PROJECT env var).", file=sys.stderr)
        return 2

    # overlay settings
    try:
        bg = parse_rgba(args.bg)
        fg = parse_rgba(args.fg)
    except Exception as e:
        print(f"ERROR: invalid color: {e}", file=sys.stderr)
        return 2

    settings = OverlaySettings(
        width=args.width,
        height=args.height,
        bg_color=bg,
        text_color=fg,
        font_family=args.font,
        font_size=args.font_size,
    )

    max_lines = clamp_max_lines(args.max_lines)

    app = QApplication([])

    overlay = SubtitleOverlay(settings=settings)
    overlay.show()

    # enforce max lines (overlay 기본 6줄이지만, 여기서도 보장)
    try:
        overlay._final_lines = deque(maxlen=max_lines)  # 내부 필드지만 목적상 사용
    except Exception:
        pass

    worker = STTTranslateWorker(
        project_id=args.project,
        stt_location=args.stt_location,
        stt_model=args.stt_model,
        translate_location=args.tr_location,
        translate_endpoint=args.tr_endpoint,
        translate_model=args.tr_model,
        seconds=float(args.seconds),
        interim_throttle_sec=float(args.interim_throttle),
        enable_interim=bool(args.interim),
        display_mode=str(args.display),
        parent=overlay,
    )
    worker.interim.connect(overlay.set_interim_line)
    worker.final.connect(overlay.add_final_line)

    def on_error(msg: str):
        QMessageBox.critical(overlay, "Worker error", msg)

    worker.error.connect(on_error)

    def on_about_to_quit():
        worker.stop()
        worker.wait(1500)

    app.aboutToQuit.connect(on_about_to_quit)

    worker.start()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
