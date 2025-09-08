# app/view/video_frame_widget.py
from PyQt5.QtWidgets import QWidget, QVBoxLayout, QLabel, QPushButton, QSizePolicy, QProgressBar
from .results_list_dialog import ResultsListDialog
from PyQt5.QtGui import QFont, QPixmap, QImage, QIcon
from PyQt5.QtCore import Qt, QSize, QThread, pyqtSignal
import cv2
import os
from constants import PALETTE_ACCENT, PALETTE_PRIMARY, FONT_FAMILY
from .utils import format_time

class VideoFrameWidget(QWidget):
    def __init__(self, video_path, parent_window):
        super().__init__()
        self.parent_window = parent_window
        self.setMouseTracking(True)
        self.hover = False
        self.video_path = video_path
        self.progress_bar = None
        self.process_thread = None
        self.init_ui()

    def init_ui(self):
        layout = QVBoxLayout(self)
        layout.setAlignment(Qt.AlignTop)
        layout.setContentsMargins(40, 40, 40, 80)
        layout.setSpacing(0)

        # --- FRAME PREVIEW ---
        frame = self.get_middle_frame(self.video_path)
        if frame is not None:
            h, w, ch = frame.shape
            bytes_per_line = ch * w
            qimg = QImage(frame.data, w, h, bytes_per_line, QImage.Format_RGB888).rgbSwapped()
            pixmap = QPixmap.fromImage(qimg)
            max_height = 420
            pixmap = pixmap.scaledToHeight(max_height, Qt.SmoothTransformation)
            self.label = QLabel()
            self.label.setPixmap(pixmap)
            self.label.setAlignment(Qt.AlignCenter)
            self.label.setStyleSheet(f"border-radius: 18px; border: 2px solid {PALETTE_ACCENT};")
            self.label.setMouseTracking(True)
            self.label.setFixedSize(pixmap.width(), pixmap.height())
            self.label.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed)
            layout.addWidget(self.label, alignment=Qt.AlignCenter)
            self.label.installEventFilter(self)
            layout.addSpacing(48)
        else:
            self.label = QLabel("No se pudo cargar el frame del vídeo.")
            self.label.setAlignment(Qt.AlignCenter)
            layout.addWidget(self.label)
            layout.addSpacing(48)

        # --- BLOQUE DE PROCESAMIENTO ---
        process_layout = QVBoxLayout()
        process_layout.setAlignment(Qt.AlignCenter)

        self.process_btn = QPushButton('  Iniciar procesamiento')
        self.process_btn.setCursor(Qt.PointingHandCursor)
        self.process_btn.setFont(QFont('Segoe UI', 32, QFont.Bold))
        self.process_btn.clicked.connect(self.start_processing)
        self.process_btn.setStyleSheet(f'''
            QPushButton {{
                background: {PALETTE_ACCENT};
                color: #fff;
                border: none;
                border-radius: 12px;
                padding: 10px 28px 10px 18px;
                font-size: 18px;
                font-family: {FONT_FAMILY};
                margin-top: 18px;
            }}
            QPushButton:hover {{
                background: #ffbe3b;
                color: {PALETTE_PRIMARY};
            }}
        ''')
        try:
            from PyQt5.QtWidgets import QStyle
            style = self.style()
            play_icon = style.standardIcon(QStyle.SP_MediaPlay)
            self.process_btn.setIcon(play_icon)
        except Exception:
            self.process_btn.setText('▶  Procesar vídeo')
        self.process_btn.setIconSize(QSize(64, 64))
        process_layout.addWidget(self.process_btn, alignment=Qt.AlignCenter)
        process_layout.addSpacing(18)

        self.progress_bar = QProgressBar(self)
        self.progress_bar.setMinimum(0)
        self.progress_bar.setMaximum(100)
        self.progress_bar.setValue(0)
        self.progress_bar.setTextVisible(True)
        self.progress_bar.setFixedHeight(90)
        self.progress_bar.setFixedWidth(900)
        self.progress_bar.setAlignment(Qt.AlignCenter)
        self.progress_bar.setStyleSheet(f'''
            QProgressBar {{
                border: 4px solid {PALETTE_ACCENT};
                border-radius: 22px;
                background: #f7f7f7;
                font-family: {FONT_FAMILY};
                font-size: 32px;
                color: {PALETTE_PRIMARY};
                padding: 2px 8px;
                text-align: center;
            }}
            QProgressBar::chunk {{
                background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 {PALETTE_ACCENT}, stop:1 {PALETTE_PRIMARY});
                border-radius: 18px;
            }}
        ''')
        self.progress_bar.hide()
        process_layout.addWidget(self.progress_bar, alignment=Qt.AlignCenter)
        process_layout.addSpacing(18)

        self.time_label = QLabel("Tiempo restante: --")
        self.time_label.setAlignment(Qt.AlignCenter)
        self.time_label.setStyleSheet(f"color: {PALETTE_PRIMARY}; font-size: 32px; font-family: {FONT_FAMILY}; margin-top: 16px;")
        self.time_label.hide()
        process_layout.addWidget(self.time_label, alignment=Qt.AlignCenter)
        process_layout.addSpacing(18)

        layout.addLayout(process_layout)
        layout.addSpacing(30)

        # Botón X centrado
        self.close_btn = QPushButton('✕', self)
        self.close_btn.setToolTip('Descartar vídeo')
        btn_size = 100
        self.close_btn.setFixedSize(btn_size, btn_size)
        self.close_btn.setStyleSheet(f'''
            QPushButton {{
                background: #111;
                color: #fff;
                border: 5px solid #fff;
                border-radius: 0px;
                font-size: 54px;
                font-family: {FONT_FAMILY};
                font-weight: bold;
            }}
            QPushButton:hover {{
                background: #333;
                color: {PALETTE_ACCENT};
                border: 5px solid {PALETTE_ACCENT};
            }}
        ''')
        self.close_btn.hide()
        self.close_btn.clicked.connect(self.on_discard)

    def show_process_btn(self):
        if hasattr(self, 'process_btn') and self.process_btn is not None:
            self.process_btn.show()

    def set_preview(self, pixmap):
        """Actualiza la previsualización del frame con un QPixmap nuevo."""
        if hasattr(self, 'label') and self.label:
            self.label.setPixmap(pixmap)

    def start_processing(self):
        self.process_btn.setEnabled(False)
        self.process_btn.hide()
        self.progress_bar.setValue(0)
        self.progress_bar.show()
        self.time_label.setText("Tiempo restante: --")
        self.time_label.show()
        self._progress_active = True

        class InferenceThread(QThread):
            progress_signal = pyqtSignal(int, int, float)
            finished_signal = pyqtSignal()
            def __init__(self, inference_manager, video_path, stride):
                super().__init__()
                self.inference_manager = inference_manager
                self.video_path = video_path
                self.stride = stride
                self._start_time = None
            def run(self):
                import time
                self._start_time = time.time()
                def progress_callback(idx, total):
                    elapsed = time.time() - self._start_time
                    self.progress_signal.emit(idx, total, elapsed)
                self.inference_manager.inference(self.video_path, progress_callback=progress_callback)
                self.finished_signal.emit()

        self.process_thread = InferenceThread(self.parent_window.inference_manager, self.video_path, 3)
        self.process_thread.progress_signal.connect(self.update_progress)
        self.process_thread.finished_signal.connect(self.processing_finished)
        self.process_thread.start()

    def update_progress(self, idx, total, elapsed):
        if total > 0:
            percent = int(100 * (idx + 1) / total)
            if percent > 100:
                percent = 100
            self.progress_bar.setValue(percent)
            self.progress_bar.setFormat(f"{percent}%")
            if idx > 5:
                avg_time = elapsed / (idx + 1)
                remaining = int(avg_time * (total - (idx + 1)))
                self.time_label.setText(f"Tiempo restante: {format_time(remaining)}")
            else:
                self.time_label.setText(f"Tiempo restante: --")
        else:
            self.progress_bar.setValue(0)
            self.progress_bar.setFormat("")
            self.time_label.setText("Tiempo restante: --")

    def processing_finished(self):
        self.progress_bar.setValue(100)
        self.progress_bar.setFormat("100%")
        self.process_btn.setEnabled(True)
        self.close_btn.setEnabled(True)
        self._progress_active = False
        self.time_label.hide()
        
        if hasattr(self, 'frame_widget') and self.frame_widget:
            self.frame_widget.hide()
        dlg = ResultsListDialog(self.video_path)
        dlg.exec_()

    def resizeEvent(self, event):
        if self.label and self.label.pixmap():
            label_w = self.label.width()
            label_h = self.label.height()
            btn_w = self.close_btn.width()
            btn_h = self.close_btn.height()
            x = self.label.x() + (label_w - btn_w) // 2
            y = self.label.y() + (label_h - btn_h) // 2
            self.close_btn.move(x, y)
        super().resizeEvent(event)

    def eventFilter(self, obj, event):
        if obj == self.label:
            if event.type() == event.Enter:
                self.close_btn.show()
            elif event.type() == event.Leave:
                self.close_btn.hide()
        return super().eventFilter(obj, event)

    def on_discard(self):
        if self.parent_window:
            self.parent_window.discard_video()
        if hasattr(self, '_progress_active') and self._progress_active:
            self.process_btn.setEnabled(True)
            self.progress_bar.hide()
            self.time_label.hide()
            self._progress_active = False
            if self.process_thread and self.process_thread.isRunning():
                self.process_thread.terminate()
                self.process_thread.wait()

    @staticmethod
    def get_middle_frame(video_path):
        try:
            cap = cv2.VideoCapture(video_path)
            if not cap.isOpened():
                return None
            total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            if total == 0:
                cap.release()
                return None
            mid = total // 2.5
            cap.set(cv2.CAP_PROP_POS_FRAMES, mid)
            ret, frame = cap.read()
            cap.release()
            if ret:
                return frame
            return None
        except Exception:
            return None
