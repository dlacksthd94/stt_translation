# google_translation.py
import os
from typing import Optional
import html

from google.cloud import translate_v3 as translate


class GoogleTranslator:
    """
    Google Cloud Translation API v3 wrapper.

    인증: GOOGLE_APPLICATION_CREDENTIALS (서비스 계정 JSON)
    프로젝트: GOOGLE_CLOUD_PROJECT 환경변수 또는 project_id 인자
    """

    def __init__(
        self,
        project_id: Optional[str] = None,
        location: str = "global",
        source_lang: str = "ko",
        target_lang: str = "en",
    ):
        self.project_id = project_id or os.environ.get("GOOGLE_CLOUD_PROJECT")
        if not self.project_id:
            raise RuntimeError(
                "GCP 프로젝트 ID가 필요합니다. "
                "환경변수 GOOGLE_CLOUD_PROJECT를 설정하거나 GoogleTranslator(project_id=...)로 넘겨주세요."
            )

        self.location = location
        self.source_lang = source_lang
        self.target_lang = target_lang

        self.client = translate.TranslationServiceClient()
        self.parent = f"projects/{self.project_id}/locations/{self.location}"

    def translate(self, text: str) -> str:
        text = (text or "").strip()
        if not text:
            return ""

        resp = self.client.translate_text(
            request={
                "parent": self.parent,
                "contents": [text],
                "mime_type": "text/plain",
                "source_language_code": self.source_lang,
                "target_language_code": self.target_lang,
            }
        )

        if not resp.translations:
            return ""

        translated = resp.translations[0].translated_text or ""
        translated = html.unescape(translated)
        return translated.strip()
