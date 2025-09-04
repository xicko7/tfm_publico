import cv2
import sys
import os
from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, QPushButton, QFileDialog, QLabel,
    QSlider, QSizePolicy, QDesktopWidget, QLineEdit, QDialog, QProgressBar
)
from PyQt5.QtGui import QFont, QPixmap, QIcon
from PyQt5.QtCore import Qt, QThread, pyqtSignal

# Paleta y fuente global
PALETTE_PRIMARY = "#11273f"
PALETTE_SECONDARY = "#b2c4e4"
PALETTE_ACCENT = "#dda11d"
PALETTE_BG = "#ffffff"
FONT_FAMILY = "'Inter', 'Segoe UI', 'Arial', sans-serif"

# AVFS - Análisis de Vídeo de Fútbol Sala
class ConfigPanel(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.init_ui()

    def init_ui(self):
        self.setStyleSheet('background-color: #f1f1e6;')
        screen = QDesktopWidget().screenGeometry()
        sw, sh = screen.width(), screen.height()
        main_layout = QHBoxLayout()
        main_layout.setSpacing(int(sw * 0.018))
        main_layout.setContentsMargins(0, 0, 0, 0)
        self.params = {}
        col1 = QVBoxLayout()
        col1.setSpacing(int(sh * 0.009))
        col2 = QVBoxLayout()
        col2.setSpacing(int(sh * 0.009))
        labels = ['Sensibilidad balón', 'Sensibilidad portería', 'Sensibilidad jugador', 'Sensibilidad pista', 'FPS Procesado', 'Sensibilidad homografía']
        num_params = len(labels)
        # Configuración de parámetros: (min, max, default)
        param_config = [
            (0, 100, 99),   # Sensibilidad balón
            (0, 100, 70),   # Sensibilidad portería
            (0, 100, 60),   # Sensibilidad jugador
            (0, 100, 10),   # Sensibilidad pista
            (1, 60, 10),    # FPS Procesado
            (0, 100, 2),    # Sensibilidad homografía
        ]
        font_size = max(10, int(sh * 0.017))
        slider_width = max(80, int(sw * 0.07))
        spin_width = max(35, int(sw * 0.032))
        self.param_defaults = {}
        for idx, i in enumerate(range(1, num_params + 1)):
            param_widget = QWidget()
            param_layout = QVBoxLayout(param_widget)
            param_layout.setSpacing(2)
            param_layout.setContentsMargins(0, 0, 0, 0)
            label = QLabel(labels[idx] if idx < len(labels) else f'Parámetro {i}')
            label.setFont(QFont('Segoe UI', font_size, QFont.Bold))
            label.setStyleSheet(f'''
                color: {PALETTE_PRIMARY};
                margin-bottom: 2px;
                font-family: {FONT_FAMILY};
            ''')
            param_layout.addWidget(label)
            h = QHBoxLayout()
            h.setContentsMargins(0, 0, 0, 0)
            # Configuración min, max, default
            min_val, max_val, default_val = param_config[idx] if idx < len(param_config) else (-100, 100, 0)
            slider = QSlider(Qt.Horizontal)
            slider.setRange(min_val, max_val)
            slider.setValue(default_val)
            slider.setStyleSheet(f'''
                QSlider::groove:horizontal {{
                    height: {max(6, int(sh*0.008))}px;
                    background: {PALETTE_SECONDARY};
                    border-radius: 4px;
                }}
                QSlider::handle:horizontal {{
                    background: {PALETTE_PRIMARY};
                    border: 2px solid {PALETTE_PRIMARY};
                    width: {max(14, int(sw*0.014))}px;
                    margin: -5px 0;
                    border-radius: 9px;
                }}
                QSlider {{ font-family: {FONT_FAMILY}; }}
            ''')
            slider.setFixedWidth(slider_width)
            spin = QLineEdit()
            spin.setText(str(default_val))
            spin.setFixedWidth(spin_width)
            spin.setAlignment(Qt.AlignRight)
            spin.setStyleSheet(f'''
                QLineEdit {{
                    background: {PALETTE_SECONDARY};
                    border: 1px solid {PALETTE_PRIMARY};
                    border-radius: 4px;
                    padding: 2px 6px;
                    font-size: {max(11, int(sh*0.015))}px;
                    color: {PALETTE_PRIMARY};
                    font-family: {FONT_FAMILY};
                }}
            ''')
            def slider_to_lineedit(val, le=spin):
                le.setText(str(val))
            def lineedit_to_slider(le=spin, s=slider, minv=min_val, maxv=max_val):
                try:
                    v = int(le.text())
                    if v < minv: v = minv
                    if v > maxv: v = maxv
                    s.setValue(v)
                except ValueError:
                    pass
            slider.valueChanged.connect(slider_to_lineedit)
            spin.editingFinished.connect(lineedit_to_slider)
            h.addWidget(slider)
            h.addSpacing(int(sw * 0.008))
            h.addWidget(spin)
            param_layout.addLayout(h)
            if idx < (num_params // 2) + (num_params % 2):
                col1.addWidget(param_widget)
            else:
                col2.addWidget(param_widget)
            self.params[f'param_{i}'] = (slider, spin, min_val, max_val, default_val)
            self.param_defaults[f'param_{i}'] = default_val
        main_layout.addStretch(1)
        main_layout.addLayout(col1)
        main_layout.addSpacing(int(sw * 0.012))
        main_layout.addLayout(col2)
        main_layout.addStretch(1)
        # Botón de reset pequeño y pegado a los parámetros (abajo derecha de col2)
        reset_btn = QPushButton()
        reset_btn.setToolTip('Restablecer valores por defecto')
        icon_size = max(14, int(sh * 0.022))
        reset_btn.setText('↺')
        reset_btn.setFont(QFont('Segoe UI', icon_size))
        reset_btn.setFixedSize(icon_size + 10, icon_size + 10)
        reset_btn.setStyleSheet(f'''
            QPushButton {{
                background: {PALETTE_SECONDARY};
                border: 1px solid {PALETTE_PRIMARY};
                border-radius: 6px;
                padding: 2px;
                color: {PALETTE_PRIMARY};
                font-family: {FONT_FAMILY};
            }}
            QPushButton:hover {{
                background: {PALETTE_ACCENT};
                color: {PALETTE_PRIMARY};
            }}
        ''')
        reset_btn.clicked.connect(self.reset_params)
        col2.addWidget(reset_btn, alignment=Qt.AlignRight)
        self.setLayout(main_layout)
        self.setMinimumWidth(int(sw * 0.28))

    def reset_params(self):
        for key, (slider, spin, minv, maxv, defaultv) in self.params.items():
            slider.setValue(defaultv)
            spin.setText(str(defaultv))

class AVFSMainWindow(QMainWindow):
    def __init__(self, selected_video_callback):
        super().__init__()
        self.selected_video_callback = selected_video_callback
        self.init_ui()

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

        config_panel = ConfigPanel()
        self.vbox.addWidget(config_panel)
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
        # TODO selected_video_callback
        self.path_label.setText(f'Vídeo seleccionado:\n{file_path}')
        # Eliminar área drag&drop si existe
        if self.frame_widget:
            self.vbox.removeWidget(self.frame_widget)
            self.frame_widget.deleteLater()
            self.frame_widget = None
        if self.video_select_area:
            self.vbox.removeWidget(self.video_select_area)
            self.video_select_area.hide()
        # Mostrar frame central
        self.frame_widget = VideoFrameWidget(file_path, self)
        self.vbox.insertWidget(3, self.frame_widget, alignment=Qt.AlignCenter)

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
    def __init__(self, video_path, parent_window):
        super().__init__()
        self.parent_window = parent_window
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

    def enterEvent(self, event):
        self.hover = True
        self.close_btn.show()
        super().enterEvent(event)

    def leaveEvent(self, event):
        self.hover = False
        self.close_btn.hide()
        super().leaveEvent(event)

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
    def __init__(self, callback=None, parent=None):
        super().__init__(parent)
        self.setWindowFlags(Qt.FramelessWindowHint | Qt.Dialog)
        self.setModal(True)
        self.setStyleSheet(f'background-color: {PALETTE_BG}; border-radius: 20px; font-family: {FONT_FAMILY};')

        layout = QVBoxLayout(self)
        screen = QDesktopWidget().screenGeometry()
        w = int(screen.width() * 0.32)
        h = int(screen.height() * 0.22)
        margin = int(min(w, h) * 0.13)
        layout.setContentsMargins(margin, margin, margin, margin)

        logo_path = os.path.join(os.path.dirname(__file__), '../assets/logo.png')
        logo_label = QLabel()
        logo_height = int(h * 0.45)
        if os.path.exists(logo_path):
            pixmap = QPixmap(logo_path)
            pixmap = pixmap.scaledToHeight(logo_height, Qt.SmoothTransformation)
            logo_label.setPixmap(pixmap)
        else:
            font_size = int(logo_height * 0.6)
            logo_label.setText('AVFS')
            logo_label.setFont(QFont('Segoe UI', font_size, QFont.Bold))
            logo_label.setStyleSheet(f'''
                color: {PALETTE_PRIMARY};
                font-family: {FONT_FAMILY};
            ''')
        logo_label.setAlignment(Qt.AlignCenter)
        layout.addWidget(logo_label)

        spinner = QProgressBar(self)
        spinner.setRange(0, 0)
        spinner_height = max(18, int(h * 0.13))
        spinner.setFixedHeight(spinner_height)
        spinner.setStyleSheet(f'''
            QProgressBar {{
                border: 2px solid {PALETTE_PRIMARY};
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
        if callback:
            self.run_callback(callback)

    def run_callback(self, callback):
        class Worker(QThread):
            finished = pyqtSignal()
            def run(self):
                callback()
                self.finished.emit()
        self._thread = Worker()
        self._thread.finished.connect(self.accept)
        self._thread.start()

def run_app(init_callback, selected_video_callback):

    app = QApplication(sys.argv)

    def show_main_window():
        window = AVFSMainWindow(selected_video_callback)
        window.show()
        app._main_window = window

    loading = LoadingDialog(callback=init_callback)
    loading.finished.connect(show_main_window)
    loading.show()
    sys.exit(app.exec_())
