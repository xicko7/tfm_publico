# app/view/video_select_area.py
from PyQt5.QtWidgets import QWidget, QVBoxLayout, QLabel
from PyQt5.QtCore import Qt
import os
from .constants import PALETTE_ACCENT, PALETTE_PRIMARY, FONT_FAMILY

class VideoSelectArea(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setAcceptDrops(True)
        self.parent_window = parent
        self.setCursor(Qt.PointingHandCursor)
        self.setMinimumHeight(420)
        self.setStyleSheet(f"""
            background: #f7f7f7;
            border: 3px dashed {PALETTE_ACCENT};
            border-radius: 22px;
            padding: 32px 24px;
        """)
        layout = QVBoxLayout(self)
        layout.setAlignment(Qt.AlignCenter)
        self.info_label = QLabel("Arrastra aquí un vídeo o haz clic para seleccionar")
        self.info_label.setStyleSheet(f"color: {PALETTE_PRIMARY}; font-family: {FONT_FAMILY}; font-size: 38px; font-weight: bold; margin-bottom: 5px;")
        self.info_label.setAlignment(Qt.AlignCenter)
        self.info_label.setMinimumHeight(420)
        layout.addWidget(self.info_label)

    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton and self.parent_window:
            self.parent_window.open_file_dialog()

    def dragEnterEvent(self, event):
        if event.mimeData().hasUrls():
            urls = event.mimeData().urls()
            if any(self.is_video_file(url.toLocalFile()) for url in urls):
                self.setStyleSheet(f"""
                    background: #fffbe7;
                    border: 3px solid {PALETTE_ACCENT};
                    border-radius: 22px;
                    padding: 32px 24px;
                """)
                event.acceptProposedAction()
            else:
                event.ignore()
        else:
            event.ignore()

    def dragLeaveEvent(self, event):
        self.setStyleSheet(f"""
            background: #f7f7f7;
            border: 3px dashed {PALETTE_ACCENT};
            border-radius: 22px;
            padding: 32px 24px;
        """)

    def dropEvent(self, event):
        self.setStyleSheet(f"""
            background: #f7f7f7;
            border: 3px dashed {PALETTE_ACCENT};
            border-radius: 22px;
            padding: 32px 24px;
        """)
        if event.mimeData().hasUrls():
            urls = event.mimeData().urls()
            for url in urls:
                file_path = url.toLocalFile()
                if self.is_video_file(file_path):
                    if self.parent_window:
                        self.parent_window.set_video_path(file_path)
                    break
        event.acceptProposedAction()

    @staticmethod
    def is_video_file(file_path):
        ext = os.path.splitext(file_path)[1].lower()
        return ext in ['.mp4', '.avi', '.mov', '.mkv']
