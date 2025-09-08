import os
import csv
from PyQt5.QtWidgets import QDialog, QVBoxLayout, QScrollArea, QWidget, QHBoxLayout, QLabel, QPushButton, QTabWidget, QSlider, QFileDialog
from PyQt5.QtCore import Qt, QUrl, QTimer
from PyQt5.QtGui import QFont, QIcon, QPixmap
import vlc
from constants import PALETTE_PRIMARY, PALETTE_ACCENT, PALETTE_BG, PALETTE_SECONDARY, FONT_FAMILY



class ResultsListDialog(QDialog):
    def __init__(self, video_path, parent=None):
        super().__init__(parent)
        self.video_path = video_path
        self.setWindowTitle('Resultados procesados')
        self.setModal(True)
        # Solo encima de otras ventanas de la app, no del sistema
        self.setWindowModality(Qt.ApplicationModal)
        self.setWindowFlags(self.windowFlags() & ~Qt.WindowStaysOnTopHint)
        self.resize(800, 650)
        self.setStyleSheet(f"""
            QDialog {{ background: {PALETTE_BG}; font-family: {FONT_FAMILY}; }}
            QTabWidget::pane {{ border: 2px solid {PALETTE_ACCENT}; border-radius: 16px; }}
            QTabBar::tab {{
                background: {PALETTE_SECONDARY};
                color: {PALETTE_PRIMARY};
                font-size: 18px;
                padding: 2px 16px;
                border-radius: 6px;
                margin: 0px 2px 0px 0;
                min-width: 200;
                min-height: 28px;
                width: auto;
            }}
            QTabBar::tab:selected {{ background: {PALETTE_ACCENT}; color: #fff; }}
            QScrollArea {{ background: {PALETTE_BG}; border-radius: 18px; }}
        """)
        # Leer y parsear el CSV
        csv_path = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))), 'harcoded.csv')
        self.tab_titles, self.items_by_tab = self._parse_csv(csv_path)
        self.init_ui(self.items_by_tab, self.tab_titles)

    def parse_time(self, text):
        # Devuelve segundos (inicio, fin) para un texto hh:mm:ss o hh:mm:ss - hh:mm:ss
        def to_sec(t):
            t = t.strip()
            if not t:
                return 0
            segs = t.split(':')
            try:
                if len(segs) == 2:
                    m, s = int(segs[0]), int(segs[1])
                    return m * 60 + s
                elif len(segs) == 3:
                    h, m, s = int(segs[0]), int(segs[1]), int(segs[2])
                    return h * 3600 + m * 60 + s
                else:
                    return 0
            except Exception:
                return 0
        if '-' in text:
            ini, fin = text.split('-')
            return to_sec(ini), to_sec(fin)
        else:
            t = to_sec(text)
            return t, t

    def _parse_csv(self, csv_path):
        def to_hhmmss(val):
            # Soporta formatos mm:ss, hh:mm:ss, mm:ss-mm:ss, etc.
            if '-' in val:
                # Rango, convertir ambos
                parts = val.split('-')
                return ' - '.join([to_hhmmss(p) for p in parts])
            t = val.strip()
            if not t:
                return ''
            segs = t.split(':')
            try:
                if len(segs) == 2:
                    m, s = int(segs[0]), int(segs[1])
                    h = m // 60
                    m = m % 60
                    return f"{h:02}:{m:02}:{s:02}"
                elif len(segs) == 3:
                    h, m, s = int(segs[0]), int(segs[1]), int(segs[2])
                    return f"{h:02}:{m:02}:{s:02}"
                else:
                    return t
            except Exception:
                return t

        tab_titles = []
        items_by_tab = []
        with open(csv_path, encoding='utf-8') as f:
            reader = csv.reader(f)
            for row in reader:
                if not row or not row[0].strip():
                    continue
                title = row[0].strip()
                items = [x.strip() for x in row[1:] if x.strip()]
                tab_titles.append(title)
                items_by_tab.append([{'text': to_hhmmss(t)} for t in items])
        while len(tab_titles) < 5:
            tab_titles.append(f'Tab {len(tab_titles)+1}')
            items_by_tab.append([])
        return tab_titles[:5], items_by_tab[:5]

    def init_ui(self, items_by_tab, tab_titles):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(20, 20, 20, 20)
        layout.setSpacing(10)

        tabs = QTabWidget(self)
        for i in range(5):
            items = items_by_tab[i] if i < len(items_by_tab) else []
            tab = self._create_tab(items)
            tabs.addTab(tab, tab_titles[i] if i < len(tab_titles) else f'Tab {i+1}')
        layout.addWidget(tabs)
        self.setLayout(layout)

    def _create_tab(self, items):
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        scroll.setStyleSheet(f'background: {PALETTE_BG}; border-radius: 18px;')

        # SVGs embebidos para iconos (flecha abajo y guardar)
        down_svg = """
        <svg width='32' height='32' viewBox='0 0 24 24' fill='none' stroke='{accent}' stroke-width='2' stroke-linecap='round' stroke-linejoin='round'><line x1='12' y1='5' x2='12' y2='19'/><polyline points='19 12 12 19 5 12'/></svg>
        """.replace('{accent}', PALETTE_ACCENT)
        save_svg = """
        <svg width='32' height='32' viewBox='0 0 24 24' fill='none' stroke='{primary}' stroke-width='2' stroke-linecap='round' stroke-linejoin='round'><path d='M19 21H5a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2h11l5 5v11a2 2 0 0 1-2 2z'/><polyline points='17 21 17 13 7 13 7 21'/><polyline points='7 3 7 8 15 8'/></svg>
        """.replace('{primary}', PALETTE_PRIMARY)

        def svg_icon(svg):
            from PyQt5.QtSvg import QSvgRenderer
            from PyQt5.QtGui import QPixmap, QPainter
            import base64
            svg_bytes = svg.encode('utf-8')
            renderer = QSvgRenderer(bytearray(svg_bytes))
            pixmap = QPixmap(32, 32)
            pixmap.fill(Qt.transparent)
            painter = QPainter(pixmap)
            renderer.render(painter)
            painter.end()
            return QIcon(pixmap)

        content = QWidget()
        vbox = QVBoxLayout(content)
        vbox.setAlignment(Qt.AlignTop)
        vbox.setSpacing(16)

        for item in items:
            row = QWidget()
            row_layout = QHBoxLayout(row)
            row_layout.setContentsMargins(12, 8, 12, 8)
            row_layout.setSpacing(18)
            label = QLabel(item['text'])
            label.setFont(QFont('Segoe UI', 18))
            label.setStyleSheet(f'color: {PALETTE_PRIMARY}; background: {PALETTE_SECONDARY}; border-radius: 8px; padding: 8px 18px;')
            row_layout.addWidget(label, stretch=2)

            # Botón flecha abajo (descargar)
            down_btn = QPushButton()
            down_btn.setText('👨‍🏫')
            down_btn.setToolTip('Vista vertical')
            down_btn.setFixedSize(48, 48)
            down_btn.setStyleSheet(f'border-radius: 12px; background: {PALETTE_ACCENT}; color: #fff;')
            # row_layout.addWidget(down_btn)

            # Botón guardar
            save_btn = QPushButton()
            save_btn.setText('💾')
            save_btn.setToolTip('Guardar')
            save_btn.setFixedSize(48, 48)
            save_btn.setStyleSheet(f'border-radius: 12px; background: {PALETTE_PRIMARY}; color: #fff;')
            # Conectar el guardado de recorte de vídeo
            save_btn.clicked.connect(lambda _, it=item: self.save_video_clip(it))
            row_layout.addWidget(save_btn)

            row.setCursor(Qt.PointingHandCursor)
            row.mousePressEvent = lambda e, it=item: self.on_item_clicked(it)
            row.setToolTip("Reproducir")
            vbox.addWidget(row)
        vbox.addStretch(1)
        content.setLayout(vbox)
        scroll.setWidget(content)
        return scroll


    def save_video_clip(self, item):
        from PyQt5.QtWidgets import QFileDialog, QMessageBox
        import subprocess
        import os
        # Obtener rango de tiempo
        text = item.get('text', '')
        try:
            ini, fin = self.parse_time(text.replace(' ', ''))
            if fin <= ini:
                fin = ini + 1
            duration = fin - ini
        except Exception as e:
            QMessageBox.critical(self, "Error", f"Error al interpretar el rango de tiempo:\n{e}")
            return
        # Obtener nombre del vídeo original
        try:
            if not os.path.isfile(self.video_path):
                raise FileNotFoundError(f"No se encontró el archivo de vídeo: {self.video_path}")
            original_video_name = os.path.splitext(os.path.basename(self.video_path))[0]
        except Exception as e:
            QMessageBox.critical(self, "Error", f"Error con el archivo de vídeo:\n{e}")
            return
        # Obtener tab_title
        tab_title = None
        for i, tab in enumerate(self.items_by_tab):
            if item in tab:
                tab_title = self.tab_titles[i]
                break
        if not tab_title:
            tab_title = "clip"
        # Formato hhmmss (o rango)
        def clean_time(t):
            return t.replace(':','').replace(' ','').replace('-','_')
        hhmmss = clean_time(text)
        default_name = f"{tab_title}_{hhmmss}_{original_video_name}.mp4"
        save_path, _ = QFileDialog.getSaveFileName(self, "Guardar recorte de vídeo", default_name, "Videos (*.mp4)")
        if not save_path:
            return
        # Ejecutar ffmpeg para recortar
        cmd = [
            'ffmpeg',
            '-y',
            '-ss', str(ini),
            '-i', self.video_path,
            '-t', str(duration),
            '-c', 'copy',
            save_path
        ]
        try:
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
            if result.returncode == 0:
                QMessageBox.information(self, "Éxito", f"Vídeo guardado en:\n{save_path}")
            else:
                msg = result.stderr or result.stdout or "Error desconocido de ffmpeg."
                QMessageBox.critical(self, "Error", f"Error al guardar el vídeo:\n{msg}")
        except subprocess.TimeoutExpired:
            QMessageBox.critical(self, "Error", "ffmpeg tardó demasiado en responder y fue cancelado.")
        except Exception as e:
            QMessageBox.critical(self, "Error", f"Error al ejecutar ffmpeg:\n{e}")
        
    def on_item_clicked(self, item):
        # Al hacer clic, abrir el diálogo de vídeo en el instante/rango
        text = item.get('text', '')
        ini, fin = self.parse_time(text.replace(' ', ''))
        # Añadir 30s antes y después
        ini = max(0, ini - 30)
        fin = fin + 30
        dlg = VideoPreviewDialog(self.video_path, ini, fin, parent=self)
        dlg.exec_()


# Diálogo de previsualización de vídeo
class VideoPreviewDialog(QDialog):
    def __init__(self, video_path, ini_sec, fin_sec, parent=None):
        # Reproducir en loop dentro del rango seleccionado
        self.loop_enabled = True
        super().__init__(parent)
        self.setWindowTitle('Previsualización de vídeo')
        self.setModal(True)
        # Solo encima de otras ventanas de la app, no del sistema
        self.setWindowModality(Qt.ApplicationModal)
        self.setWindowFlags(self.windowFlags() & ~Qt.WindowStaysOnTopHint)
        self.resize(1200, 800)
        self.setStyleSheet('background: #222; color: #fff;')
        self.video_path = video_path
        self.ini_sec = ini_sec
        self.fin_sec = fin_sec
        self.instance = vlc.Instance()
        self.mediaplayer = self.instance.media_player_new()
        self.slider = QSlider(Qt.Horizontal)
        self.slider.setRange(0, 1000)
        self.slider.setStyleSheet('background: #444;')
        self.play_btn = QPushButton('▶')
        self.play_btn.setFixedSize(48, 48)
        self.play_btn.setStyleSheet('background: #333; color: #fff; border-radius: 12px; font-size: 22px;')
        self.play_btn.clicked.connect(self.toggle_play)
        layout = QVBoxLayout(self)
        # Widget de vídeo
        self.video_frame = QWidget(self)
        self.video_frame.setStyleSheet('background: #000;')
        layout.addWidget(self.video_frame)
        # Botón para pantalla completa
        self.fullscreen_btn = QPushButton('⛶')
        self.fullscreen_btn.setFixedSize(48, 48)
        self.fullscreen_btn.setStyleSheet('background: #333; color: #fff; border-radius: 12px; font-size: 22px;')
        self.fullscreen_btn.setToolTip('Pantalla completa')
        self.fullscreen_btn.clicked.connect(self.toggle_fullscreen)
        controls = QHBoxLayout()
        controls.addWidget(self.play_btn)
        controls.addWidget(self.slider)
        controls.addWidget(self.fullscreen_btn)
        layout.addLayout(controls)
        self.setLayout(layout)
        # Integrar VLC con el widget de vídeo
        if os.name == 'nt':
            self.mediaplayer.set_hwnd(int(self.video_frame.winId()))
        else:
            self.mediaplayer.set_xwindow(self.video_frame.winId())
        media = self.instance.media_new(self.video_path)
        self.mediaplayer.set_media(media)
        self.mediaplayer.play()
        self.mediaplayer.set_time(int(self.ini_sec * 1000))
        self.play_btn.setText('⏸')
        self.slider.sliderMoved.connect(self.on_slider_moved)
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.update_ui)
        self.timer.start(200)
        self.duration = None
        self.user_is_seeking = False


    def toggle_fullscreen(self):
        if self.isFullScreen():
            self.showNormal()
        else:
            self.showFullScreen()

        # Reproducir en loop dentro del rango seleccionado
        self.loop_enabled = True

    def closeEvent(self, event):
        # Detener y liberar el reproductor VLC al cerrar la ventana, robusto ante errores
        try:
            if hasattr(self, 'mediaplayer') and self.mediaplayer is not None:
                try:
                    self.mediaplayer.stop()
                except Exception:
                    pass
                try:
                    self.mediaplayer.release()
                except Exception:
                    pass
                self.mediaplayer = None
        except Exception:
            pass
        try:
            if hasattr(self, 'instance') and self.instance is not None:
                try:
                    self.instance.release()
                except Exception:
                    pass
                self.instance = None
        except Exception:
            pass
        event.accept()

    def toggle_play(self):
        if self.mediaplayer.is_playing():
            self.mediaplayer.pause()
            self.play_btn.setText('▶')
        else:
            self.mediaplayer.play()
            self.play_btn.setText('⏸')

    def on_slider_moved(self, val):
        # Mover dentro del rango
        t = self.ini_sec + (self.fin_sec - self.ini_sec) * (val/1000)
        self.mediaplayer.set_time(int(t*1000))
        self.user_is_seeking = True

    def update_ui(self):
        if self.mediaplayer is None:
            return
        # Obtener duración solo una vez
        if self.duration is None:
            dur = self.mediaplayer.get_length()
            if dur > 0:
                self.duration = dur/1000
        pos = self.mediaplayer.get_time()/1000
        # Actualiza slider
        if not self.user_is_seeking and self.duration is not None:
            rel = (pos - self.ini_sec) / (self.fin_sec - self.ini_sec)
            rel = max(0, min(1, rel))
            self.slider.blockSignals(True)
            self.slider.setValue(int(rel * 1000))
            self.slider.blockSignals(False)
        self.user_is_seeking = False
        # Si se pasa del rango, vuelve al inicio del rango y sigue reproduciendo (loop)
        if pos > self.fin_sec and self.loop_enabled:
            self.mediaplayer.set_time(int(self.ini_sec * 1000))
            self.mediaplayer.play()
            self.play_btn.setText('⏸')
        elif pos > self.fin_sec:
            self.mediaplayer.pause()
            self.play_btn.setText('▶')
