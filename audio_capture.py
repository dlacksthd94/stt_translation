# audio_capture.py
from __future__ import annotations

import time
from dataclasses import dataclass
from pprint import pprint
from typing import Generator, Optional

import numpy as np
import soundcard as sc


def pick_loopback_mic():
    mics = sc.all_microphones(include_loopback=True)
    pprint(mics)
    loopbacks = [m for m in mics if m.isloopback]
    pprint(loopbacks)
    if not loopbacks:
        raise RuntimeError("Loopback(시스템 사운드 캡처) 장치를 찾지 못했습니다.")
    return loopbacks[0]
    # return mics[5]


@dataclass
class CaptureConfig:
    samplerate: int = 48000
    channels: int = 2
    block_frames: int = 2048  # 한 번에 읽을 프레임 수 (지연/부하 트레이드오프)


class AudioCapture:
    """
    soundcard loopback microphone로 시스템 오디오를 캡처합니다.

    blocks(): float32 PCM 블록을 yield (shape=(frames, channels))
    """

    def __init__(self, mic: Optional[sc.Microphone] = None, config: CaptureConfig = CaptureConfig()):
        self.mic = mic or pick_loopback_mic()
        self.config = config

    def blocks(self, seconds: Optional[float] = None) -> Generator[np.ndarray, None, None]:
        """
        float32 PCM 블록을 yield 합니다. shape = (block_frames, channels)
        seconds가 None이면 무한 스트림입니다.
        """
        sr = self.config.samplerate
        ch = self.config.channels
        n = self.config.block_frames

        with self.mic.recorder(samplerate=sr, channels=ch) as rec:
            if seconds is None:
                while True:
                    yield rec.record(numframes=n)
            else:
                total_frames = int(seconds * sr)
                remaining = total_frames
                while remaining > 0:
                    take = min(n, remaining)
                    yield rec.record(numframes=take)
                    remaining -= take


def rms_dbfs(block: np.ndarray, eps: float = 1e-12) -> float:
    """
    블록 레벨을 dBFS로 계산 (0 dBFS가 최대)
    """
    block = np.asarray(block, dtype=np.float32)
    if block.size == 0:
        return -120.0
    rms = float(np.sqrt(np.mean(block * block)))
    return 20.0 * np.log10(max(rms, eps))


if __name__ == "__main__":
    # 간단 테스트:
    # 1) loopback mic 찾기 + 목록 출력
    # 2) 5초 캡처하면서 레벨(dBFS) 출력

    cfg = CaptureConfig(samplerate=48000, channels=2, block_frames=2048)
    cap = AudioCapture(config=cfg)

    duration_sec = 5.0
    print(f"\n[TEST] Capturing {duration_sec:.1f}s @ {cfg.samplerate}Hz, ch={cfg.channels}, block={cfg.block_frames} frames")
    print("[TEST] Play some audio now (YouTube, music, etc.)...\n")

    t0 = time.time()
    block_count = 0
    frames_total = 0

    for b in cap.blocks(seconds=duration_sec):
        block_count += 1
        frames_total += b.shape[0]
        level = rms_dbfs(b)
        print(f"level: {level:7.2f} dBFS | block shape={b.shape}")

    t1 = time.time()
    print(f"\n[TEST] Done. Elapsed: {(t1 - t0):.2f}s, blocks: {block_count}, frames: {frames_total}")
