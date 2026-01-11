# google_stt.py
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Iterable, Iterator, Optional

import numpy as np
from google.api_core.client_options import ClientOptions
from google.api_core.exceptions import GoogleAPICallError
from google.cloud.speech_v2 import SpeechClient
from google.cloud.speech_v2.types import cloud_speech as cs
from google.protobuf.duration_pb2 import Duration


# =========================
# Data models
# =========================
@dataclass(frozen=True)
class STTConfig:
    project_id: str
    location: str = "global"          # global / us / asia-northeast1 등
    recognizer_id: str = "_"          # '_' = implicit recognizer
    language_codes: tuple[str, ...] = ("ko-KR",)
    model: str = "chirp_3"

    sample_rate_hz: int = 48000
    audio_channel_count: int = 1      # mono로 보낼 거면 1

    interim_results: bool = True
    enable_voice_activity_events: bool = True


@dataclass(frozen=True)
class STTResult:
    text: str
    is_final: bool
    stability: Optional[float] = None
    confidence: Optional[float] = None


# =========================
# Helpers
# =========================
def endpoint_for_location(location: str) -> Optional[str]:
    """
    Speech-to-Text V2는 리소스 location과 API endpoint location이 일치해야 합니다.
    - global: 기본 endpoint(speech.googleapis.com) 사용
    - 그 외: "{location}-speech.googleapis.com" 사용 (예: us-speech.googleapis.com)
    """
    loc = (location or "global").strip()
    if loc == "global":
        return None
    return f"{loc}-speech.googleapis.com"


def f32_block_to_int16le_mono_bytes(block: np.ndarray) -> bytes:
    """
    soundcard가 주는 float32 [-1, 1] PCM 블록(모노/스테레오)을
    mono int16le bytes로 변환.
    """
    x = np.asarray(block, dtype=np.float32)

    # (frames, channels) -> mono
    if x.ndim == 2:
        x = x.mean(axis=1)
    elif x.ndim != 1:
        raise ValueError(f"Unexpected block shape: {x.shape}")

    x = np.clip(x, -1.0, 1.0)
    i16 = (x * 32767.0).astype(np.int16)
    return i16.tobytes()


def chunk_bytes(data: bytes, max_chunk_size: int = 24000) -> Iterator[bytes]:
    """
    스트리밍 요청 message 크기를 안전하게 유지하기 위해 bytes 분할.
    """
    for i in range(0, len(data), max_chunk_size):
        yield data[i : i + max_chunk_size]


# =========================
# Main STT class
# =========================
class GoogleSTT:
    def __init__(self, config: STTConfig, client: Optional[SpeechClient] = None):
        self.config = config

        # ✅ location에 맞는 엔드포인트 자동 설정 (문제의 핵심 해결)
        if client is not None:
            self.client = client
            self.api_endpoint = None
        else:
            ep = endpoint_for_location(config.location)
            self.api_endpoint = ep
            if ep:
                self.client = SpeechClient(client_options=ClientOptions(api_endpoint=ep))
            else:
                self.client = SpeechClient()

        self.recognizer = (
            f"projects/{config.project_id}/locations/{config.location}/recognizers/{config.recognizer_id}"
        )

        # 헤더 없는 PCM(linear16)은 explicit_decoding_config가 필요합니다.
        self._recognition_config = cs.RecognitionConfig(
            language_codes=list(config.language_codes),
            model=config.model,
            explicit_decoding_config=cs.ExplicitDecodingConfig(
                encoding=cs.ExplicitDecodingConfig.AudioEncoding.LINEAR16,
                sample_rate_hertz=config.sample_rate_hz,
                audio_channel_count=config.audio_channel_count,
            ),
        )

        self._streaming_config = cs.StreamingRecognitionConfig(
            config=self._recognition_config,
            streaming_features=cs.StreamingRecognitionFeatures(
                interim_results=config.interim_results,
                enable_voice_activity_events=config.enable_voice_activity_events,
            ),
        )

    def stream_recognize(self, audio_chunks: Iterable[bytes]) -> Iterator[STTResult]:
        """
        audio_chunks: PCM int16le bytes 청크 iterable
        yield: STTResult
        """

        def request_iter() -> Iterator[cs.StreamingRecognizeRequest]:
            # 첫 요청은 반드시 config 포함
            yield cs.StreamingRecognizeRequest(
                recognizer=self.recognizer,
                streaming_config=self._streaming_config,
            )
            # 이후는 오디오만
            for chunk in audio_chunks:
                if not chunk:
                    continue
                for sub in chunk_bytes(chunk):
                    yield cs.StreamingRecognizeRequest(audio=sub)

        try:
            responses = self.client.streaming_recognize(requests=request_iter())
            for resp in responses:
                for result in resp.results:
                    if not result.alternatives:
                        continue
                    alt = result.alternatives[0]
                    text = alt.transcript or ""
                    if not text.strip():
                        continue
                    yield STTResult(
                        text=text,
                        is_final=bool(result.is_final),
                        stability=getattr(result, "stability", None),
                        confidence=getattr(alt, "confidence", None),
                    )
        except GoogleAPICallError as e:
            raise RuntimeError(f"Google STT streaming failed: {e!r}") from e


# =========================
# Simple test
# =========================
if __name__ == "__main__":
    """
    간단 테스트:
    - audio_capture.py의 loopback 캡처를 사용해 N초 동안 시스템 오디오를 받아
      한국어 자막(중간/최종)을 콘솔에 출력합니다.

    필요:
      pip install google-cloud-speech soundcard numpy
      gcloud auth application-default login
      GOOGLE_CLOUD_PROJECT 환경변수 설정
    """

    project_id = os.getenv("GOOGLE_CLOUD_PROJECT")
    if not project_id:
        raise RuntimeError(
            "환경변수 GOOGLE_CLOUD_PROJECT가 없습니다.\n"
            "예) Windows: set GOOGLE_CLOUD_PROJECT=your-project-id"
        )

    # ✅ location/model을 환경변수로 쉽게 바꿀 수 있게
    # chirp_3를 쓰려면 global이 아니라 us / asia-northeast1 같은 곳을 사용해야 합니다.
    location = os.getenv("GOOGLE_CLOUD_LOCATION", "us")
    model = os.getenv("GOOGLE_CLOUD_STT_MODEL", "chirp_3")

    from audio_capture import AudioCapture, CaptureConfig

    cap_cfg = CaptureConfig(samplerate=48000, channels=2, block_frames=2048)
    cap = AudioCapture(config=cap_cfg)

    stt_cfg = STTConfig(
        project_id=project_id,
        location=location,
        language_codes=("ko-KR",),
        model=model,
        sample_rate_hz=cap_cfg.samplerate,
        audio_channel_count=1,  # mono로 변환해서 보냄
        interim_results=True,
    )

    stt = GoogleSTT(stt_cfg)

    duration_sec = float(os.getenv("STT_TEST_SECONDS", "30"))
    print(f"[TEST] Project={project_id}")
    print(f"[TEST] Location={location}, Model={model}")
    print(f"[TEST] Endpoint={'(default global)' if not stt.api_endpoint else stt.api_endpoint}")
    print(f"[TEST] Loopback capture -> Google STT(V2) streaming for {duration_sec:.1f}s")
    print("[TEST] 지금 시스템에서 한국어 음성이 나오게 해보세요.\n")

    def audio_bytes_stream() -> Iterator[bytes]:
        for block in cap.blocks(seconds=duration_sec):
            yield f32_block_to_int16le_mono_bytes(block)

    last_print = ""
    for r in stt.stream_recognize(audio_bytes_stream()):
        tag = "FINAL " if r.is_final else "INTERIM"
        if not r.is_final and r.text == last_print:
            continue
        last_print = r.text
        print(f"{tag}: {r.text}")

    print("\n[TEST] Done.")
