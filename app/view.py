from types import SimpleNamespace
from inference.inference import InferenceManager
import cv2
import torch
import sys
import os
from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QPushButton, QFileDialog, QLabel,
    QSizePolicy, QDesktopWidget, QDialog, QProgressBar
)
from PyQt5.QtGui import QFont, QPixmap, QIcon
from PyQt5.QtCore import Qt, QThread, pyqtSignal, QSize

# Paleta y fuente global
PALETTE_PRIMARY = "#11273f"
PALETTE_SECONDARY = "#b2c4e4"
PALETTE_ACCENT = "#dda11d"
PALETTE_BG = "#ffffff"
FONT_FAMILY = "'Inter', 'Segoe UI', 'Arial', sans-serif"
SEG_MODEL_PATH = os.getenv("SEG_MODEL_PATH")
KP_MODEL_PATH = os.getenv("KP_MODEL_PATH")
DEVICE = 'cuda:0' if torch.cuda.is_available() else 'cpu'
SEG_IMG_SIZE = 1024
KP_IMG_SIZE = 1024
IOU_THRESHOLD = 0.1
SEG_CLASSES = [0, 1, 2, 3]
INFERENCE_BATCH = 1
STRIDE = 3
SEG_MAX_DETS = [1, 2, 35, 1]
SEG_CONFIDENCES = [0.01, 0.1, 0.2, 0.75]
KP_CONFIDENCE = 0.99

def format_time(seconds):
    days = int(seconds // 86400)
    hours = int((seconds % 86400) // 3600)
    minutes = int((seconds % 3600) // 60)
    seconds = int(seconds % 60)
    time_str = ""
    if days > 0:
        time_str += f"{days}d "
    if hours > 0 or days > 0:
        time_str += f"{hours}h "
    if minutes > 0 or hours > 0 or days > 0:
        time_str += f"{minutes}min "
    time_str += f"{seconds}segs"
    return time_str


def inference_callback(result, idx):
    import time
    time.sleep(0.5)
    # self.out.write(
    # cv2.imshow("Inference", 
    #         result.plot(
    #             conf = True, # conf (bool): Whether to plot detection confidence scores.
    #             line_width = 1, # line_width (float | None): Line width of bounding boxes. If None, scaled to image size.
    #             font_size = 1, # font_size (float | None): Font size for text. If None, scaled to image size.
    #             font = "Arial.ttf", # font (str): Font to use for text.
    #             pil = False, # pil (bool): Whether to return the image as a PIL Image.
    #             img = None, # img (np.ndarray | None): Image to plot on. If None, uses original image.
    #             im_gpu = None, # im_gpu (torch.Tensor | None): Normalized image on GPU for faster mask plotting.
    #             kpt_radius = 5, # kpt_radius (int): Radius of drawn keypoints.
    #             kpt_line = True, # kpt_line (bool): Whether to draw lines connecting keypoints.
    #             labels = True, # labels (bool): Whether to plot labels of bounding boxes.
    #             boxes = True, # boxes (bool): Whether to plot bounding boxes.
    #             masks = True, # masks (bool): Whether to plot masks.
    #             probs = True, # probs (bool): Whether to plot classification probabilities.
    #             show = False, # show (bool): Whether to display the annotated image.
    #             save = False, # save (bool): Whether to save the annotated image.
    #             filename = None, # filename (str | None): Filename to save image if save is True.
    #             color_mode = "class", # color_mode (str): Specify the color mode, e.g., 'instance' or 'class'.          
    #             txt_color = (255, 255, 255),
    # ))
    # cv2.waitKey(1)


# Thread to initialize inference manager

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
            inference_callback=inference_callback,
        ))

        self.show()

    def init_ui(self):
        self.setWindowTitle('AVFS - Análisis de Vídeo de Fútbol Sala')
        self.setWindowIcon(QIcon(os.path.join(os.path.dirname(__file__), '../assets/logo.png')) if os.path.exists(os.path.join(os.path.dirname(__file__), '../assets/logo.png')) else QIcon())
        self.setStyleSheet(f"QMainWindow {{ background-color: {PALETTE_BG}; font-family: {FONT_FAMILY}; }}")
        self.setWindowFlags(self.windowFlags() & ~Qt.FramelessWindowHint)
        self.setWindowState(Qt.WindowActive)

        screen = QDesktopWidget().screenGeometry()
        sw, sh = screen.width(), screen.height()

        central = QWidget()
        self.vbox = QVBoxLayout()
        self.vbox.setAlignment(Qt.AlignTop)

        logo_path = os.path.join(os.path.dirname(__file__), '../assets/logo.png')
        logo = QLabel()
        logo_height = int(sh * 0.32)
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

        self.vbox.addSpacing(int(sh * 0.025))

        # Widget de selección de vídeo o frame
        self.video_select_area = VideoSelectArea(self)
        self.vbox.addWidget(self.video_select_area, alignment=Qt.AlignCenter)
        self.frame_widget = None

        self.path_label = QLabel('')
        self.path_label.setFont(QFont('Segoe UI', max(11, int(sh * 0.018))))
        self.path_label.setStyleSheet(f'color: #333; margin-top: {int(sh*0.018)}px;')
        self.path_label.setAlignment(Qt.AlignCenter)
        self.vbox.addWidget(self.path_label)

        self.vbox.addStretch(1)

        central.setLayout(self.vbox)
        self.setCentralWidget(central)

        min_w = max(800, int(sw * 0.7))
        min_h = max(600, int(sh * 0.7))
        self.setMinimumSize(min_w, min_h)
        self.centralWidget().setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.showMaximized()

    def open_file_dialog(self):
        options = QFileDialog.Options()
        file_path, _ = QFileDialog.getOpenFileName(self, 'Seleccionar vídeo', '', 'Vídeos (*.mp4 *.avi *.mov *.mkv);;Todos los archivos (*)', options=options)
        if file_path:
            self.set_video_path(file_path)
        else:
            self.path_label.setText('No se seleccionó ningún archivo.')


    def set_video_path(self, file_path):
        self.video_path = file_path
        class ComputeETAThread(QThread):
            finished_signal = pyqtSignal(int)
            def run(self_inner):
                self.inference_manager.set_video(file_path)
                self_inner.finished_signal.emit(self.inference_manager.get_processing_time_in_secs(file_path, STRIDE))

        # Eliminar área drag&drop si existe
        if self.frame_widget:
            self.vbox.removeWidget(self.frame_widget)
            self.frame_widget.deleteLater()
            self.frame_widget = None
        if self.video_select_area:
            self.vbox.removeWidget(self.video_select_area)
            self.video_select_area.hide()
        # Mostrar frame central
        self.frame_widget = VideoFrameWidget(file_path, self, start_callback=lambda: self.inference_manager.inference(file_path))
        self.vbox.insertWidget(3, self.frame_widget, alignment=Qt.AlignCenter)

        loading = LoadingDialog(parent=self)
        self._init_thread = ComputeETAThread()
        self._init_thread.finished_signal.connect(lambda x: self.path_label.setText("Tiempo estimado: " + format_time(x)))
        self._init_thread.finished_signal.connect(lambda *_: loading.accept())
        loading.show()
        self._init_thread.start()
        

    def discard_video(self):
        # Eliminar widget de frame
        if self.frame_widget:
            self.vbox.removeWidget(self.frame_widget)
            self.frame_widget.deleteLater()
            self.frame_widget = None
        # Restaurar área drag&drop
        self.vbox.insertWidget(3, self.video_select_area, alignment=Qt.AlignCenter)
        self.video_select_area.show()
        self.path_label.setText('')

# Widget para mostrar el frame central del vídeo y botón de descartar
class VideoFrameWidget(QWidget):
    def __init__(self, video_path, parent_window, start_callback=None):
        super().__init__()
        self.parent_window = parent_window
        self.start_callback = start_callback
        self.setMouseTracking(True)
        self.hover = False
        self.video_path = video_path
        self.init_ui()

    def init_ui(self):
        layout = QVBoxLayout(self)
        layout.setAlignment(Qt.AlignCenter)
        # Extraer frame central
        frame = self.get_middle_frame(self.video_path)
        if frame is not None:
            h, w, ch = frame.shape
            bytes_per_line = ch * w
            from PyQt5.QtGui import QImage
            qimg = QImage(frame.data, w, h, bytes_per_line, QImage.Format_RGB888).rgbSwapped()
            pixmap = QPixmap.fromImage(qimg)
            max_height = 220
            pixmap = pixmap.scaledToHeight(max_height, Qt.SmoothTransformation)
            self.label = QLabel()
            self.label.setPixmap(pixmap)
            self.label.setAlignment(Qt.AlignCenter)
            self.label.setStyleSheet(f"border-radius: 18px; border: 2px solid {PALETTE_ACCENT};")
            self.label.setMouseTracking(True)
            layout.addWidget(self.label)
            # Filtro de eventos para mostrar la cruz solo sobre la imagen
            self.label.installEventFilter(self)

            # Botón de iniciar procesamiento (play)
            self.process_btn = QPushButton('  Iniciar procesamiento')
            self.process_btn.setCursor(Qt.PointingHandCursor)
            self.process_btn.setFont(QFont('Segoe UI', 18, QFont.Bold))
            if self.start_callback is not None:
                self.process_btn.clicked.connect(self.start_callback)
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
            # Icono de play (usa estándar de Qt si está disponible, si no, emoji)
            try:
                from PyQt5.QtGui import QIcon
                from PyQt5.QtWidgets import QStyle
                style = self.style()
                play_icon = style.standardIcon(QStyle.SP_MediaPlay)
                self.process_btn.setIcon(play_icon)
            except Exception:
                self.process_btn.setText('▶  Procesar vídeo')
            self.process_btn.setIconSize(QSize(32, 32))
            layout.addWidget(self.process_btn, alignment=Qt.AlignCenter)
        else:
            self.label = QLabel("No se pudo cargar el frame del vídeo.")
            self.label.setAlignment(Qt.AlignCenter)
            layout.addWidget(self.label)

        # Botón X centrado, blanco sobre fondo negro, más grande
        self.close_btn = QPushButton('✕', self)
        self.close_btn.setToolTip('Descartar vídeo')
        btn_size = 60
        self.close_btn.setFixedSize(btn_size, btn_size)
        self.close_btn.setStyleSheet(f'''
            QPushButton {{
                background: #111;
                color: #fff;
                border: 3px solid #fff;
                border-radius: 0px;
                font-size: 32px;
                font-family: {FONT_FAMILY};
                font-weight: bold;
            }}
            QPushButton:hover {{
                background: #333;
                color: {PALETTE_ACCENT};
                border: 3px solid {PALETTE_ACCENT};
            }}
        ''')
        self.close_btn.hide()
        self.close_btn.clicked.connect(self.on_discard)

    def resizeEvent(self, event):
        # Centrar el botón X sobre el frame
        if self.label and self.label.pixmap():
            label_w = self.label.width()
            label_h = self.label.height()
            btn_w = self.close_btn.width()
            btn_h = self.close_btn.height()
            # Centrar sobre la imagen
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
            mid = total // 2
            cap.set(cv2.CAP_PROP_POS_FRAMES, mid)
            ret, frame = cap.read()
            cap.release()
            if ret:
                return frame
            return None
        except Exception:
            return None

# Widget fusionado: área grande clickable y drag&drop
class VideoSelectArea(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setAcceptDrops(True)
        self.parent_window = parent
        self.setCursor(Qt.PointingHandCursor)
        self.setMinimumHeight(220)
        self.setStyleSheet(f"""
            background: #f7f7f7;
            border: 3px dashed {PALETTE_ACCENT};
            border-radius: 22px;
            padding: 32px 24px;
        """)
        layout = QVBoxLayout(self)
        layout.setAlignment(Qt.AlignCenter)
        self.info_label = QLabel("Arrastra aquí un vídeo o haz clic para seleccionar")
        self.info_label.setStyleSheet(f"color: {PALETTE_PRIMARY}; font-family: {FONT_FAMILY}; font-size: 17px; font-weight: bold; margin-bottom: 10px;")
        self.info_label.setAlignment(Qt.AlignCenter)
        self.info_label.setMinimumHeight(220)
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



        # Mensaje de carga
        msg_label = QLabel("Calculando tiempo estimado")
        msg_label.setAlignment(Qt.AlignCenter)
        msg_label.setFont(QFont('Segoe UI', max(14, int(h * 0.13)), QFont.Bold))
        msg_label.setStyleSheet(f'color: {PALETTE_PRIMARY}; margin-bottom: 10px; font-family: {FONT_FAMILY}; border: none;')
        layout.addWidget(msg_label)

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

def run_app():
    app = QApplication(sys.argv)
    window = AVFSMainWindow()
    app._main_window = window
    return app
