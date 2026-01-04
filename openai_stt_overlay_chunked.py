import os
import io
import time
import wave
import queue
import threading
import numpy as np
import soundcard as sc
from scipy.signal import resample_poly
from PySide6 import QtWidgets

from overlay_common import Overlay
from openai import OpenAI

TEXT_Q: "queue.Queue[str]" = queue.Queue()

# ====== 설정 ======
API_MODEL = "gpt-4o-mini-transcribe"  # 또는 "gpt-4o-transcribe" :contentReference[oaicite:2]{index=2}
CAPTURE_SR = 48000
UPLOAD_SR = 16000                    # wav 업로드를 단순화(16k mono)
CHUNK_SEC = 2.0                      # 업로드 단위(짧을수록 더 실시간, 하지만 요청 수↑)

client = OpenAI()

def pick_loopback_mic():
    mics = sc.all_microphones(include_loopback=True)
    loopbacks = [m for m in mics if m.isloopback]
    if not loopbacks:
        raise RuntimeError("Loopback 장치를 찾지 못했습니다.")
    return loopbacks[0]

def float_to_int16(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, -1.0, 1.0)
    return (x * 32767.0).astype(np.int16)

def make_wav_bytes(pcm_i16: np.ndarray, sr: int) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)  # int16
        wf.setframerate(sr)
        wf.writeframes(pcm_i16.tobytes())
    buf.seek(0)
    return buf.read()

def stt_worker():
    mic = pick_loopback_mic()
    print("Using loopback device:", mic.name)

    frames_per_chunk = int(CAPTURE_SR * CHUNK_SEC)

    with mic.recorder(samplerate=CAPTURE_SR) as rec:
        while True:
            data = rec.record(numframes=frames_per_chunk)
            if data.ndim == 2 and data.shape[1] > 1:
                mono = data.mean(axis=1)
            else:
                mono = data.reshape(-1)

            # 48k -> 16k
            mono = resample_poly(mono, up=UPLOAD_SR, down=CAPTURE_SR)
            pcm_i16 = float_to_int16(mono)
            wav_bytes = make_wav_bytes(pcm_i16, UPLOAD_SR)

            # OpenAI transcriptions API 호출
            # (문서의 Python 예시는 client.audio.transcriptions.create 형태) :contentReference[oaicite:3]{index=3}
            try:
                transcription = client.audio.transcriptions.create(
                    model=API_MODEL,
                    file=("chunk.wav", wav_bytes, "audio/wav"),
                    # response_format="text",  # 원하면 text로 :contentReference[oaicite:4]{index=4}
                    language="ko",
                )
                text = transcription.text.strip()
                if text:
                    TEXT_Q.put(text)
            except Exception as e:
                TEXT_Q.put(f"[API 오류] {e}")
                time.sleep(0.5)

def main():
    if not os.environ.get("OPENAI_API_KEY"):
        raise RuntimeError("환경변수 OPENAI_API_KEY를 설정하세요.")

    threading.Thread(target=stt_worker, daemon=True).start()

    app = QtWidgets.QApplication([])
    w = Overlay(TEXT_Q)
    w.move(80, 80)
    w.show()
    app.exec()

if __name__ == "__main__":
    main()
