import os
import time
import wave
import queue
import threading
import numpy as np
import soundcard as sc
from scipy.signal import resample_poly
from PySide6 import QtWidgets

from overlay import Overlay
from faster_whisper import WhisperModel

TEXT_Q: "queue.Queue[str]" = queue.Queue()

# ====== 설정 ======
TARGET_SR = 16000          # whisper용
CAPTURE_SR = 48000         # loopback 캡처에 흔한 샘플레이트
CHUNK_SEC = 1.0            # 실시간성 vs 정확도 타협값 (0.5~1.5 조절)
MODEL_NAME = "medium"       # "base", "small", "medium" 등

def pick_loopback_mic():
    """
    윈도우 기본 출력(스피커)에 대응하는 loopback 장치를 하나 고른다.
    환경마다 이름이 달라서, include_loopback=True로 첫 번째 loopback을 쓰는 방식.
    """
    mics = sc.all_microphones(include_loopback=True)
    loopbacks = [m for m in mics if m.isloopback]
    if not loopbacks:
        raise RuntimeError("Loopback(시스템 사운드 캡처) 장치를 찾지 못했습니다. 사운드 장치/권한을 확인하세요.")
    return loopbacks[0]

def float_to_int16(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, -1.0, 1.0)
    return (x * 32767.0).astype(np.int16)

def stt_worker():
    # GPU 있으면 cuda, 없으면 cpu로 자동 fallback 가능하게
    device = "cuda" if os.environ.get("CUDA_VISIBLE_DEVICES") is not None else "cpu"
    # compute_type은 GPU면 float16, CPU면 int8/float32 등 상황에 맞춰 조정 가능
    model = WhisperModel(MODEL_NAME, device=device, compute_type="auto")

    mic = pick_loopback_mic()
    print("Using loopback device:", mic.name)

    frames_per_chunk = int(CAPTURE_SR * CHUNK_SEC)

    with mic.recorder(samplerate=CAPTURE_SR) as rec:
        while True:
            data = rec.record(numframes=frames_per_chunk)  # shape: (frames, channels)
            if data.ndim == 2 and data.shape[1] > 1:
                mono = data.mean(axis=1)
            else:
                mono = data.reshape(-1)

            # 리샘플: 48k -> 16k
            if CAPTURE_SR != TARGET_SR:
                mono = resample_poly(mono, up=TARGET_SR, down=CAPTURE_SR)

            audio_i16 = float_to_int16(mono)

            # faster-whisper transcribe
            segments, info = model.transcribe(audio_i16, language="en")
            text = "".join([s.text for s in segments]).strip()
            if text:
                TEXT_Q.put(text)

def main():
    threading.Thread(target=stt_worker, daemon=True).start()

    app = QtWidgets.QApplication([])
    w = Overlay(TEXT_Q)
    w.move(80, 80)
    w.show()
    app.exec()

if __name__ == "__main__":
    main()
