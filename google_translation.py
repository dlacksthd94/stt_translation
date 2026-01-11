# google_translation.py
from __future__ import annotations

import os
import time
from dataclasses import dataclass
from typing import Optional

from google.api_core.client_options import ClientOptions
from google.api_core.exceptions import GoogleAPICallError
from google.cloud import translate_v3 as translate


# =========================
# Data models
# =========================
@dataclass(frozen=True)
class TranslationConfig:
    project_id: str
    location: str = "global"          # 보통 global 사용. (AutoML/Glossary 쓰면 비-global 필요) :contentReference[oaicite:2]{index=2}
    source_language: str = "ko"
    target_language: str = "en"

    # "best" built-in model: general/nmt (명시해도 되고 생략해도 기본이 NMT) :contentReference[oaicite:3]{index=3}
    model: str = "general/nmt"

    # API endpoint 선택: global/us/eu (멀티리전) :contentReference[oaicite:4]{index=4}
    endpoint: str = "global"          # "global" | "us" | "eu"

    mime_type: str = "text/plain"


# =========================
# Helpers
# =========================
def endpoint_for_translation(endpoint: str) -> str:
    ep = (endpoint or "global").strip().lower()
    if ep == "us":
        return "translate-us.googleapis.com"
    if ep == "eu":
        return "translate-eu.googleapis.com"
    return "translate.googleapis.com"  # global :contentReference[oaicite:5]{index=5}


def normalize_model_name(project_id: str, location: str, model: Optional[str]) -> Optional[str]:
    """
    translate_text 요청의 model 필드는 다음 형태를 기대합니다:
      - general model: projects/{project}/locations/{location}/models/general/nmt (또는 general/base) :contentReference[oaicite:6]{index=6}
      - AutoML model:  projects/{project}/locations/{location}/models/{model-id}

    model이 None이면 기본(NMT)이 자동 선택됩니다. :contentReference[oaicite:7]{index=7}
    """
    if not model:
        return None

    m = model.strip()
    if m.startswith("projects/"):
        return m

    # 흔히 넣는 축약형 처리
    if m in ("nmt", "general/nmt"):
        return f"projects/{project_id}/locations/{location}/models/general/nmt"
    if m in ("base", "general/base"):
        return f"projects/{project_id}/locations/{location}/models/general/base"

    # 그 외는 사용자가 model-id만 준 것으로 보고 AutoML 경로로 구성
    # (진짜 AutoML 모델을 쓰려면 location은 보통 global이 아니라 리전이어야 함) :contentReference[oaicite:8]{index=8}
    return f"projects/{project_id}/locations/{location}/models/{m}"


# =========================
# Main translator
# =========================
class GoogleTranslator:
    def __init__(self, config: TranslationConfig, client: Optional[translate.TranslationServiceClient] = None):
        self.config = config

        if client is not None:
            self.client = client
        else:
            api_endpoint = endpoint_for_translation(config.endpoint)
            self.client = translate.TranslationServiceClient(
                client_options=ClientOptions(api_endpoint=api_endpoint)
            )

        self.parent = f"projects/{config.project_id}/locations/{config.location}"
        self.model_name = normalize_model_name(config.project_id, config.location, config.model)

        # 아주 단순 캐시(반복 interim 번역 비용 줄이기)
        self._cache: dict[tuple[str, str, str, Optional[str]], str] = {}

    def translate_text(self, text: str) -> str:
        text = (text or "").strip()
        if not text:
            return ""

        key = (text, self.config.source_language, self.config.target_language, self.model_name)
        if key in self._cache:
            return self._cache[key]

        req = translate.TranslateTextRequest(
            parent=self.parent,
            contents=[text],
            mime_type=self.config.mime_type,
            source_language_code=self.config.source_language,
            target_language_code=self.config.target_language,
        )
        if self.model_name:
            req.model = self.model_name

        try:
            resp = self.client.translate_text(request=req)
            out = resp.translations[0].translated_text if resp.translations else ""
        except GoogleAPICallError as e:
            raise RuntimeError(f"Google Translation failed: {e!r}") from e

        # 캐시 크기 제한 (너무 커지면 메모리 잡아먹으니 간단히 컷)
        if len(self._cache) > 2000:
            self._cache.clear()
        self._cache[key] = out
        return out


# =========================
# Streaming STT -> Translate test
# =========================
if __name__ == "__main__":
    """
    테스트:
    - audio_capture.py (loopback) -> google_stt.py (streaming STT) -> translate (en)
    - INTERIM은 과도한 API 호출을 피하려고 throttle (기본 0.35초)
    - FINAL은 매번 번역

    필요:
      pip install google-cloud-translate google-cloud-speech soundcard numpy
      gcloud auth application-default login
      GOOGLE_CLOUD_PROJECT 환경변수 설정
    """

    project_id = os.getenv("GOOGLE_CLOUD_PROJECT")
    if not project_id:
        raise RuntimeError(
            "환경변수 GOOGLE_CLOUD_PROJECT가 없습니다.\n"
            "예) Windows: set GOOGLE_CLOUD_PROJECT=your-project-id"
        )

    # STT 구성은 google_stt.py 쪽의 환경변수 그대로 사용 권장
    # - GOOGLE_CLOUD_LOCATION (예: us / asia-northeast1 / global)
    # - GOOGLE_CLOUD_STT_MODEL (예: chirp_3 / short ...)
    from audio_capture import AudioCapture, CaptureConfig
    from google_stt import GoogleSTT, STTConfig, f32_block_to_int16le_mono_bytes

    cap_cfg = CaptureConfig(samplerate=48000, channels=2, block_frames=2048)
    cap = AudioCapture(config=cap_cfg)

    stt_location = os.getenv("GOOGLE_CLOUD_LOCATION", "us")
    stt_model = os.getenv("GOOGLE_CLOUD_STT_MODEL", "chirp_3")
    stt_seconds = float(os.getenv("STT_TEST_SECONDS", "30"))

    stt_cfg = STTConfig(
        project_id=project_id,
        location=stt_location,
        language_codes=("ko-KR",),
        model=stt_model,
        sample_rate_hz=cap_cfg.samplerate,
        audio_channel_count=1,
        interim_results=True,
    )
    stt = GoogleSTT(stt_cfg)

    # 번역은 보통 global location으로 충분하고, endpoint만 us/eu/global 중 선택 가능 :contentReference[oaicite:9]{index=9}
    tr_cfg = TranslationConfig(
        project_id=project_id,
        location=os.getenv("GOOGLE_CLOUD_TRANSLATE_LOCATION", "global"),
        source_language="ko",
        target_language="en",
        model=os.getenv("GOOGLE_CLOUD_TRANSLATE_MODEL", "general/nmt"),
        endpoint=os.getenv("GOOGLE_CLOUD_TRANSLATE_ENDPOINT", "global"),  # global/us/eu
    )
    translator = GoogleTranslator(tr_cfg)

    print(f"[TEST] Project={project_id}")
    print(f"[TEST] STT  location={stt_location}, model={stt_model}")
    print(f"[TEST] TR   location={tr_cfg.location}, endpoint={tr_cfg.endpoint}, model={tr_cfg.model}")
    print(f"[TEST] Streaming STT -> Translate for {stt_seconds:.1f}s")
    print("[TEST] 지금 시스템에서 한국어 음성이 나오게 해보세요.\n")

    def audio_bytes_stream():
        for block in cap.blocks(seconds=stt_seconds):
            yield f32_block_to_int16le_mono_bytes(block)

    # interim 번역 호출 제한
    interim_throttle_sec = float(os.getenv("INTERIM_THROTTLE_SEC", "0.35"))
    last_interim_at = 0.0
    last_interim_text = ""

    for r in stt.stream_recognize(audio_bytes_stream()):
        ko = r.text.strip()
        if not ko:
            continue

        if r.is_final:
            en = translator.translate_text(ko)
            print(f"\n[FINAL KO] {ko}")
            print(f"[FINAL EN] {en}")
            # final이 나오면 interim 상태 초기화(화면 흔들림 감소)
            last_interim_text = ""
            last_interim_at = 0.0
        else:
            now = time.time()
            if ko == last_interim_text:
                continue
            if (now - last_interim_at) < interim_throttle_sec:
                continue

            last_interim_text = ko
            last_interim_at = now
            en = translator.translate_text(ko)
            print(f"[INTERIM] {ko}  ->  {en}")

    print("\n[TEST] Done.")
