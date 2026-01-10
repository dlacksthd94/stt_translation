# google_stt.py
import queue
import re
import time
import numpy as np
import soundcard as sc
from scipy.signal import resample_poly
from google.cloud import speech
from pprint import pprint

from google_translation import GoogleTranslator

# ===== 설정 =====
CAPTURE_SR = 48000
STT_SR = 16000
CHUNK_MS = 1000
# LANGUAGE_CODE, SOURCE_LANG, TARGET_LANG = "en-US", "en", "ko"
LANGUAGE_CODE, SOURCE_LANG, TARGET_LANG = "ko-KR", "ko", "en"
INTERIM_RESULTS = False


def pick_loopback_mic():
    mics = sc.all_microphones(include_loopback=True)
    pprint(mics)
    loopbacks = [m for m in mics if m.isloopback]
    pprint(loopbacks)
    if not loopbacks:
        raise RuntimeError("Loopback(시스템 사운드 캡처) 장치를 찾지 못했습니다.")
    return loopbacks[1]
    # return mics[5]


def float_to_int16_bytes(x: np.ndarray) -> bytes:
    x = np.clip(x, -1.0, 1.0)
    i16 = (x * 32767.0).astype(np.int16)
    return i16.tobytes()


def audio_chunk_generator():
    mic = pick_loopback_mic()
    print("Using loopback device:", mic.name)

    frames_per_chunk = int(CAPTURE_SR * (CHUNK_MS / 1000.0))

    with mic.recorder(samplerate=CAPTURE_SR) as rec:
        while True:
            data = rec.record(numframes=frames_per_chunk)
            # print(data.sum())
            if data.ndim == 2 and data.shape[1] > 1:
                mono = data.mean(axis=1)
            else:
                mono = data.reshape(-1)

            mono = resample_poly(mono, up=STT_SR, down=CAPTURE_SR)
            yield float_to_int16_bytes(mono)


def _sanitize_transcript(s: str) -> str:
    if s is None:
        return ""
    s = s.replace("\u200b", "")  # ZWSP
    s = re.sub(r"[\r\t]+", " ", s)
    s = re.sub(r"[ ]{2,}", " ", s)
    return s.strip()


def _has_visible_text(s: str) -> bool:
    return bool(re.search(r"[A-Za-z0-9]", s))


def run_google_streaming_stt(text_q: "queue.Queue[str]"):
    """
    - interim(부분 결과): 영어 원문으로 오버레이에 표시(덮어쓰기)
    - final(확정 결과): 영->한 번역 후 오버레이에 표시(누적 느낌)
    """
    client = speech.SpeechClient()

    config = speech.RecognitionConfig(
        encoding=speech.RecognitionConfig.AudioEncoding.LINEAR16,
        sample_rate_hertz=STT_SR,
        language_code=LANGUAGE_CODE,
        # enable_automatic_punctuation=True,
    )

    streaming_config = speech.StreamingRecognitionConfig(
        config=config,
        interim_results=INTERIM_RESULTS,
    )

    def audio_requests():
        for chunk in audio_chunk_generator():
            yield speech.StreamingRecognizeRequest(audio_content=chunk)

    # 번역기 (final만 사용)
    translator = GoogleTranslator(source_lang=SOURCE_LANG, target_lang=TARGET_LANG)

    # 표시 상태
    final_ko_buffer = ""   # 번역된 확정 자막(누적)
    interim_en = ""        # 임시 영어(덮어쓰기)
    last_sent = ""
    last_sent_time = 0.0

    # 흔들림/지워짐 방지 파라미터
    MIN_INTERIM_LEN = 2
    SHRINK_GUARD_RATIO = 0.55
    MIN_UPDATE_INTERVAL = 0.12

    try:
        responses = client.streaming_recognize(
            config=streaming_config,
            requests=audio_requests(),
        )

        for response in responses:
            if not response.results:
                continue

            result = response.results[0]
            if not result.alternatives:
                continue

            text_en = _sanitize_transcript(result.alternatives[0].transcript)
            print(text_en)

            # 빈/무의미 텍스트는 무시
            if not text_en or not _has_visible_text(text_en):
                continue

            now = time.time()

            if result.is_final:
                # ✅ final만 번역
                try:
                    text_ko = translator.translate(text_en)
                except Exception:
                    # 번역 실패 시 원문 fallback
                    text_ko = text_en

                if text_ko:
                    if final_ko_buffer and not final_ko_buffer.endswith(("\n", " ")):
                        final_ko_buffer += "\n"
                    final_ko_buffer += text_ko

                interim_en = ""  # 확정되면 임시 제거
                composed = final_ko_buffer.strip()

            else:
                # interim은 영어 그대로
                if len(text_en) < MIN_INTERIM_LEN:
                    continue

                interim_en = text_en

                # 화면에는 "확정 한글 + (임시 영어)" 형태로 보여줌
                # 임시 영어는 괄호로 표시(취향)
                if final_ko_buffer:
                    composed = f"{final_ko_buffer.strip()}\n({interim_en})"
                else:
                    composed = f"({interim_en})"

                # 급격한 축소 업데이트 무시
                if last_sent and len(composed) < int(len(last_sent) * SHRINK_GUARD_RATIO):
                    continue

                # 너무 자주 덮어쓰기 방지
                if (now - last_sent_time) < MIN_UPDATE_INTERVAL:
                    continue

            # 중복 방지
            if composed and composed != last_sent:
                text_q.put(composed)
                last_sent = composed
                last_sent_time = now

    except Exception as e:
        text_q.put(f"[Google STT 오류] {e}")
