# app/view/loading_dialog.py
from PyQt5.QtWidgets import QDialog, QVBoxLayout, QProgressBar, QDesktopWidget
from PyQt5.QtCore import Qt
from .constants import PALETTE_BG, PALETTE_PRIMARY, PALETTE_SECONDARY, PALETTE_ACCENT, FONT_FAMILY

class LoadingDialog(QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowFlags(Qt.FramelessWindowHint | Qt.Dialog)
        self.setModal(True)
        self.setStyleSheet(f'background-color: {PALETTE_BG}; border-radius: 20px; border: 3px solid {PALETTE_PRIMARY}; font-family: {FONT_FAMILY};')

        layout = QVBoxLayout(self)
        screen = QDesktopWidget().screenGeometry()
        w = int(screen.width() * 0.32)
        h = int(screen.height() * 0.22)
        margin = int(min(w, h) * 0.13)
        layout.setContentsMargins(margin, margin, margin, margin)

        spinner = QProgressBar(self)
        spinner.setRange(0, 0)
        spinner_height = max(18, int(h * 0.13))
        spinner.setFixedHeight(spinner_height)
        spinner.setStyleSheet(f'''
            QProgressBar {{
                border: none;
                border-radius: 8px;
                background: {PALETTE_SECONDARY};
                font-family: {FONT_FAMILY};
            }}
            QProgressBar::chunk {{
                background: {PALETTE_ACCENT};
            }}
        ''')
        layout.addWidget(spinner)
        self.setFixedSize(w, h)

        self._thread = None
        return
