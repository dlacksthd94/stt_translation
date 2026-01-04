# overlay_common.py
import queue
from PySide6 import QtWidgets, QtCore, QtGui

class Overlay(QtWidgets.QWidget):
    def __init__(
        self,
        text_q: "queue.Queue[str]",
        min_w: int = 1300,
        max_w: int = 1300,
        max_h: int = 300,          # ✅ 최대 높이(픽셀)
        keep_last_lines: int = 6,  # ✅ 텍스트 자체도 너무 길어지면 마지막 N줄만 유지(안정적)
    ):
        super().__init__()
        self.text_q = text_q
        self.min_w = min_w
        self.max_w = max_w
        self.max_h = max_h
        self.keep_last_lines = keep_last_lines

        self.setWindowFlags(
            QtCore.Qt.FramelessWindowHint |
            QtCore.Qt.WindowStaysOnTopHint |
            QtCore.Qt.Tool
        )
        self.setAttribute(QtCore.Qt.WA_TranslucentBackground, True)

        # ✅ QLabel 대신 QPlainTextEdit: 자동 줄바꿈 + 높이 제한 + 아래쪽 유지가 쉬움
        self.text = QtWidgets.QPlainTextEdit(self)
        self.text.setReadOnly(True)
        self.text.setFrameStyle(QtWidgets.QFrame.NoFrame)
        self.text.setVerticalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOff)
        self.text.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOff)
        self.text.setWordWrapMode(QtGui.QTextOption.WrapAtWordBoundaryOrAnywhere)

        # 폰트
        f = self.text.font()
        f.setPointSize(14)  # 28px 느낌 원하면 setPixelSize로 조절 가능
        self.text.setFont(f)

        # ✅ 배경/둥근모서리: QPlainTextEdit은 style에 padding/round가 먹힘
        self.text.setStyleSheet("""
            QPlainTextEdit {
                color: white;
                font-size: 28px;
                background: rgba(0,0,0,150);
                border-radius: 12px;
                padding: 12px 18px;
            }
        """)

        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0,0,0,0)
        layout.addWidget(self.text)

        # ✅ 폭/높이 제한
        self.text.setMinimumWidth(self.min_w)
        self.text.setMaximumWidth(self.max_w)
        self.text.setMaximumHeight(self.max_h)

        # 드래그
        self._drag_pos = None

        # 텍스트 폴링
        self.timer = QtCore.QTimer(self)
        self.timer.timeout.connect(self.pull_text)
        self.timer.start(50)

        # 초기 표시
        self._set_text("자막 준비중...")

    def _set_text(self, s: str):
        """
        - 텍스트가 너무 길어지면 마지막 N줄만 유지(텍스트 자체를 잘라냄)
        - 항상 아래쪽(최신)이 보이도록 커서를 끝으로 이동
        - 폭은 sizeHint 기반으로 min~max 범위로 맞추되, 높이는 max_h로 클립
        """
        if self.keep_last_lines is not None and self.keep_last_lines > 0:
            lines = s.splitlines()
            if len(lines) > self.keep_last_lines:
                s = "\n".join(lines[-self.keep_last_lines:])

        self.text.setPlainText(s)

        # ✅ 항상 최신(아래쪽)이 보이게
        cursor = self.text.textCursor()
        cursor.movePosition(QtGui.QTextCursor.End)
        self.text.setTextCursor(cursor)
        self.text.ensureCursorVisible()

        # ✅ 폭을 내용에 맞춰 min~max로 클램프 (높이는 max_h로 클립됨)
        doc = self.text.document()
        doc.setTextWidth(self.max_w)  # wrap 계산 기준

        # 문서가 wrap된 뒤의 "권장 폭"을 대략 추정
        # sizeHint는 때때로 작게 나와서, 현재 폭을 유지하며 clamp만 수행하는 게 안정적
        current_w = self.text.width()
        target_w = max(self.min_w, min(self.max_w, current_w if current_w > 0 else self.min_w))
        self.text.setFixedWidth(target_w)

        # 위젯 크기 재계산(높이는 max_h에서 멈춤)
        self.text.updateGeometry()
        self.adjustSize()

    def pull_text(self):
        last = None
        try:
            while True:
                last = self.text_q.get_nowait()
        except queue.Empty:
            pass

        if last:
            self._set_text(last)

    # 드래그 이동
    def mousePressEvent(self, e):
        if e.button() == QtCore.Qt.LeftButton:
            self._drag_pos = e.globalPosition().toPoint() - self.frameGeometry().topLeft()

    def mouseMoveEvent(self, e):
        if self._drag_pos is not None:
            self.move(e.globalPosition().toPoint() - self._drag_pos)

    def mouseReleaseEvent(self, e):
        self._drag_pos = None
