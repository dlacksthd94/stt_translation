import os
import queue
import threading
from PySide6 import QtWidgets

from overlay import Overlay
from google_stt import run_google_streaming_stt

SOURCE_LANG, TARGET_LANG = 'en', 'ko'
SOURCE_LANG, TARGET_LANG = 'en', 'ko'

def main():
    # 서비스키 환경변수 체크
    if not os.environ.get("GOOGLE_APPLICATION_CREDENTIALS"):
        raise RuntimeError(
            "GOOGLE_APPLICATION_CREDENTIALS 환경변수에 서비스 계정 JSON 경로를 설정하세요."
        )

    text_q: "queue.Queue[str]" = queue.Queue()

    # STT 워커 스레드 시작
    threading.Thread(target=run_google_streaming_stt, args=(text_q,), daemon=True).start()

    # UI 실행
    app = QtWidgets.QApplication([])
    w = Overlay(text_q)
    w.move(80, 80)
    w.show()
    app.exec()

if __name__ == "__main__":
    main()
