
from types import SimpleNamespace
from inference.inference import InferenceManager
import sys
import os
from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QFileDialog, QLabel, QSizePolicy, QDesktopWidget, QWidget, QVBoxLayout
)
from PyQt5.QtGui import QFont, QIcon, QPixmap
from PyQt5.QtCore import Qt

# Importar constantes y utilidades
from .constants import (
    PALETTE_PRIMARY, PALETTE_SECONDARY, PALETTE_ACCENT, PALETTE_BG, FONT_FAMILY,
    SEG_MODEL_PATH, KP_MODEL_PATH, DEVICE, SEG_IMG_SIZE, KP_IMG_SIZE, IOU_THRESHOLD,
    SEG_CLASSES, INFERENCE_BATCH, STRIDE, SEG_MAX_DETS, SEG_CONFIDENCES, KP_CONFIDENCE, LOGO_ROUTE
)
from .video_select_area import VideoSelectArea
from .video_frame_widget import VideoFrameWidget
from PyQt5.QtGui import QImage
import numpy as np


class AVFSMainWindow(QMainWindow):
    def __init__(self):
        print("Initializing main window...")
        super().__init__()
        self.init_ui()
        self.inference_manager = InferenceManager(args=SimpleNamespace(
            seg_model_path=SEG_MODEL_PATH,
            seg_classes=SEG_CLASSES,
            seg_confidences=SEG_CONFIDENCES, # TODO get from user
            seg_img_size=SEG_IMG_SIZE,
            iou_threshold=IOU_THRESHOLD,
            kp_model_path=KP_MODEL_PATH,
            kp_confidence=KP_CONFIDENCE,
            kp_img_size=KP_IMG_SIZE,
            batch=INFERENCE_BATCH,
            max_dets=SEG_MAX_DETS,
            stride=STRIDE, # TODO get from user
            device=DEVICE,
            inference_callback=self.inference_callback,
        ))

        self.show()

    def init_ui(self):
        self.setWindowTitle('AVFS - Análisis de Vídeo de Fútbol Sala')
        self.setWindowIcon(QIcon(os.path.join(os.path.dirname(__file__), LOGO_ROUTE)) if os.path.exists(os.path.join(os.path.dirname(__file__), LOGO_ROUTE)) else QIcon())
        self.setStyleSheet(f"QMainWindow {{ background-color: {PALETTE_BG}; font-family: {FONT_FAMILY}; }}")
        self.setWindowFlags(self.windowFlags() & ~Qt.FramelessWindowHint)
        self.setWindowState(Qt.WindowActive)

        screen = QDesktopWidget().screenGeometry()
        sw, sh = screen.width(), screen.height()

        central = QWidget()
        self.vbox = QVBoxLayout()
        self.vbox.setAlignment(Qt.AlignTop)
        self.vbox.setSpacing(0)

        # --- LOGO ---
        logo_path = os.path.join(os.path.dirname(__file__), LOGO_ROUTE)
        logo = QLabel()
        logo_height = int(sh * 0.30)  # Más pequeño y arriba
        if os.path.exists(logo_path):
            pixmap = QPixmap(logo_path)
            pixmap = pixmap.scaledToHeight(logo_height, Qt.SmoothTransformation)
            logo.setPixmap(pixmap)
        else:
            logo.setText('AVFS')
            logo.setFont(QFont('Segoe UI', int(logo_height * 0.45), QFont.Bold))
            logo.setStyleSheet(f'''
                color: {PALETTE_PRIMARY};
                font-family: {FONT_FAMILY};
            ''')
        logo.setAlignment(Qt.AlignCenter)
        self.vbox.addWidget(logo)
        self.vbox.addSpacing(10)

        # --- ÁREA DE SELECCIÓN O FRAME ---
        self.video_select_area = VideoSelectArea(self)
        self.frame_widget = None
        self.vbox.addWidget(self.video_select_area, alignment=Qt.AlignCenter)
        self.vbox.addSpacing(10)

        # --- PATH LABEL (opcional, puede ir debajo del frame) ---
        self.path_label = QLabel('')
        self.path_label.setFont(QFont('Segoe UI', max(18, int(sh * 0.035))))
        self.path_label.setStyleSheet(f'color: #333; margin-top: {int(sh*0.035)}px;')
        self.path_label.setAlignment(Qt.AlignCenter)
        self.vbox.addWidget(self.path_label)
        self.vbox.addSpacing(10)

        self.vbox.addStretch(1)

        central.setLayout(self.vbox)
        self.setCentralWidget(central)

        min_w = max(800, int(sw * 0.7))
        min_h = max(600, int(sh * 0.7))
        self.setMinimumSize(min_w, min_h)
        self.centralWidget().setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.showMaximized()

    def inference_callback(self, result, idx):
        if False and hasattr(self, 'frame_widget') and self.frame_widget:
            # img = result.plot()  # Probablemente BGR uint8
            img = result.orig_img

            # Convertir BGR -> RGB
            if img.ndim == 3 and img.shape[2] == 3:
                img = img[..., ::-1].copy()  # ahora RGB y contiguo
                h, w, ch = img.shape
                bytes_per_line = ch * w
                qimg = QImage(img.data, w, h, bytes_per_line, QImage.Format_RGB888)
            elif img.ndim == 3 and img.shape[2] == 4:
                # Si viniera con alfa (RGBA)
                h, w, ch = img.shape
                bytes_per_line = ch * w
                qimg = QImage(img.data, w, h, bytes_per_line, QImage.Format_RGBA8888)
            elif img.ndim == 2:
                # Escala de grises
                h, w = img.shape
                qimg = QImage(img.data, w, h, w, QImage.Format_Grayscale8)
            else:
                raise ValueError(f"Forma de imagen no soportada: {img.shape}")

            # Copia para asegurarnos de que los datos persisten
            pixmap = QPixmap.fromImage(qimg.copy())
            self.frame_widget.set_preview(pixmap)


    def open_file_dialog(self):
        options = QFileDialog.Options()
        file_path, _ = QFileDialog.getOpenFileName(self, 'Seleccionar vídeo', '', 'Vídeos (*.mp4 *.avi *.mov *.mkv);;Todos los archivos (*)', options=options)
        if file_path:
            self.set_video_path(file_path)

    def set_video_path(self, file_path):
        self.video_path = file_path

        # Eliminar área drag&drop si existe
        if self.frame_widget:
            self.vbox.removeWidget(self.frame_widget)
            self.frame_widget.deleteLater()
            self.frame_widget = None
        if self.video_select_area:
            self.vbox.removeWidget(self.video_select_area)
            self.video_select_area.hide()
        self.inference_manager.set_video(file_path)
        # Mostrar frame central
        self.frame_widget = VideoFrameWidget(file_path, self, start_callback=lambda: self.inference_manager.inference(file_path))
        # Insertar justo después del logo y spacing (índice 2)
        self.vbox.insertWidget(2, self.frame_widget, alignment=Qt.AlignCenter)
        self.frame_widget.show_process_btn()

    def discard_video(self):
        # Eliminar widget de frame
        if self.frame_widget:
            self.vbox.removeWidget(self.frame_widget)
            self.frame_widget.deleteLater()
            self.frame_widget = None
        # Restaurar área drag&drop en la posición correcta
        self.vbox.insertWidget(2, self.video_select_area, alignment=Qt.AlignCenter)
        self.video_select_area.show()
        self.path_label.setText('')


    # Las clases VideoFrameWidget, VideoSelectArea y LoadingDialog han sido movidas a archivos separados en app/view/

def run_app():
    app = QApplication(sys.argv)
    window = AVFSMainWindow()
    app._main_window = window
    return app
