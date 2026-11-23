"""Interface temps réel : Capture webcam et traitement asynchrone pour FaceAnon."""
import cv2
import queue
import numpy as np
from PySide6.QtCore import Qt, QTimer, QThread, Signal
from PySide6.QtWidgets import QFileDialog
from PySide6.QtWidgets import (QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, 
                              QPushButton, QLabel, QComboBox, QCheckBox)
from ..utils.image_utils import load_image
from .image_viewer import ImageViewer
from ..utils.config import Settings
from ..core.service import ProcessingService
from ..core.blending import compose

STYLE = """
QMainWindow, QWidget { background: #101723; color: #e7edf7; font-family: 'Segoe UI'; font-size: 10pt; }
QPushButton { background: #26364c; padding: 9px 15px; border: 1px solid #415571; border-radius: 6px; }
QPushButton:hover { background: #354e6c; }
QPushButton:disabled { background: #1b2534; color: #778397; }
QPushButton#danger { background: #7c1414; font-weight: bold; }
QPushButton#primary { background: #147c61; font-weight: bold; }
QComboBox { background: #192437; padding: 5px; border: 1px solid #334157; }
"""

class VideoCaptureThread(QThread):
    """Thread producteur : Lit la webcam sans bloquer le traitement ni l'IHM."""
    frame_captured = Signal(np.ndarray)
    
    def __init__(self, camera_index=0, parent=None):
        super().__init__(parent)
        self.camera_index = camera_index
        self.running = False
        
    def run(self):
        self.running = True
        cap = cv2.VideoCapture(self.camera_index)
        
        while self.running:
            ret, frame = cap.read()
            if ret:
                # On émet le signal avec l'image (copie pour éviter les conflits mémoire)
                self.frame_captured.emit(frame.copy())
            else:
                self.msleep(10) # Pause si la caméra lag
                
        cap.release()
        
    def stop(self):
        self.running = False

import dataclasses
import threading

class RealtimeProcessThread(QThread):
    frame_processed = Signal(object)
    
    def __init__(self, service, settings, reference_face, input_queue, donor_image=None, fast_mode=True, model_choice="gan_maison", parent=None):
        super().__init__(parent)
        self.service = service
        self.settings = settings
        self.reference_face = reference_face
        self.donor_image = donor_image  # Requis par swapper.swap()
        self.input_queue = input_queue
        self.fast_mode = fast_mode
        self.model_choice = model_choice
        self.running = False
        
        self.new_ref_image = None
        self.ref_lock = threading.Lock()
        
    def set_reference_image(self, image):
        """Injecte une nouvelle image de référence depuis l'interface."""
        with self.ref_lock:
            self.new_ref_image = image

    def set_fast_mode(self, enabled):
        self.fast_mode = enabled

    def run(self):
        self.running = True
        print(f"Chargement du pipeline (InsightFace + Modèle : {self.model_choice})...")

        # Sélection et activation du swapper backend
        if self.model_choice == "simswap512":
            cfg = dataclasses.replace(self.settings, crop_size=512)
            pipeline = self.service.pipeline(cfg, swapper_backend="simswap")
            print("Générateur actif : SimSwap 512 officiel")
        elif self.model_choice == "simswap224":
            cfg = dataclasses.replace(self.settings, crop_size=224)
            pipeline = self.service.pipeline(cfg, swapper_backend="simswap")
            print("Générateur actif : SimSwap 224 officiel")
        else:
            cfg = dataclasses.replace(self.settings, crop_size=512)
            pipeline = self.service.pipeline(cfg, swapper_backend="gan_maison")
            print("Générateur actif : GAN Maison 512 (Élève distillé 8 blocs)")

        print("Modèles prêts pour le rendu temps réel !")
        
        while self.running:
            # --- 1. VÉRIFICATION D'UNE NOUVELLE RÉFÉRENCE ---
            with self.ref_lock:
                img_to_detect = self.new_ref_image
                self.new_ref_image = None
                
            if img_to_detect is not None:
                ref_faces = pipeline.recognizer.detect(img_to_detect)
                if ref_faces:
                    self.donor_image = img_to_detect
                    self.reference_face = ref_faces[0]
                    print("Nouvelle identité appliquée avec succès !")
                else:
                    print("Aucun visage trouvé sur cette image.")

            # --- 2. TRAITEMENT DU FLUX WEBCAM ---
            try:
                frame = self.input_queue.get(timeout=0.1)
            except queue.Empty:
                continue

            processed_frame = frame.copy()
            faces = []
            try:
                faces = pipeline.recognizer.detect(processed_frame)
                
                # Échange de visage uniquement si on a l'image ET le visage de référence
                if self.reference_face is not None and self.donor_image is not None:
                    # En mode rapide, désactivation de BiSeNet pour maintenir un bon FPS en temps réel
                    use_segmentation = (not self.fast_mode) and self.settings.segmentation
                    for face_cible in faces:
                        patch = pipeline.swapper.swap(
                            processed_frame,
                            face_cible,
                            self.donor_image,
                            self.reference_face,
                            segmentation=use_segmentation
                        )
                        processed_frame, _ = compose(
                            processed_frame,
                            patch,
                            protected_faces=(),
                            photometric=self.settings.photometric
                        )
            except Exception as e:
                print(f"Erreur IA temps réel: {e}")

            # Émission garantie même en cas d'erreur ponctuelle pour éviter de figer la vidéo
            self.frame_processed.emit({"image": processed_frame, "faces": faces})
                
    def stop(self):
        self.running = False

class RealtimeWindow(QMainWindow):
    def __init__(self, service, settings, reference_face=None, donor_image=None, parent=None):
        super().__init__(parent)
        self.setWindowTitle("FaceAnon — Temps Réel")
        self.resize(1000, 700)
        self.setStyleSheet(STYLE)
        
        self.service = service
        self.settings = settings
        self.reference_face = reference_face
        self.donor_image = donor_image
        
        self._build_ui()
        
        # Files d'attente
        self.frame_queue = queue.Queue(maxsize=2)
        
        # Threads
        self.capture_thread = None
        self.process_thread = None
        
        # Timer d'affichage
        self.display_timer = QTimer(self)
        self.display_timer.timeout.connect(self._update_display)
        
        # Image buffer
        self.current_display_data = None
        self.is_running = False

    def _build_ui(self):
        root = QWidget()
        self.setCentralWidget(root)
        layout = QVBoxLayout(root)
        
        # Header
        header = QHBoxLayout()
        title = QLabel("Flux Vidéo en Direct")
        title.setStyleSheet("font-size: 16pt; font-weight: bold; color: #65e1b4;")
        header.addWidget(title)
        
        self.cam_combo = QComboBox()
        self.cam_combo.addItems(["Caméra 0", "Caméra 1", "Caméra 2"])
        header.addWidget(QLabel("Source :"))
        header.addWidget(self.cam_combo)

        self.model_combo = QComboBox()
        self.model_combo.addItem("GAN Maison 512 (Élève distillé)", "gan_maison")
        self.model_combo.addItem("SimSwap 224 (Officiel)", "simswap224")
        self.model_combo.addItem("SimSwap 512 (Officiel)", "simswap512")
        header.addWidget(QLabel("Modèle :"))
        header.addWidget(self.model_combo)

        header.addStretch()
        layout.addLayout(header)
        
        # Viewer (réutilisation de votre composant)
        self.viewer = ImageViewer("Le flux démarrera ici...")
        layout.addWidget(self.viewer, 1)
        
        # Controls
        controls = QHBoxLayout()
        self.start_btn = QPushButton("Démarrer la capture")
        self.start_btn.setObjectName("primary")
        self.stop_btn = QPushButton("Arrêter")
        self.stop_btn.setObjectName("danger")
        self.stop_btn.setEnabled(False)
        
        self.change_ref_btn = QPushButton("Changer le visage de référence...")
        self.change_ref_btn.setEnabled(False) # Activé uniquement quand le flux tourne
        
        controls.addWidget(self.start_btn)
        controls.addWidget(self.stop_btn)
        controls.addWidget(self.change_ref_btn)

        self.fast_chk = QCheckBox("Mode rapide (30 FPS)")
        self.fast_chk.setToolTip("Désactive le parsing BiSeNet pour un flux vidéo fluide")
        self.fast_chk.setChecked(True)
        self.fast_chk.toggled.connect(self._on_fast_mode_toggled)
        controls.addWidget(self.fast_chk)

        controls.addStretch()
        
        layout.addLayout(controls)
        
        # Connections
        self.start_btn.clicked.connect(self.start_stream)
        self.stop_btn.clicked.connect(self.stop_stream)
        self.change_ref_btn.clicked.connect(self._change_reference_live)

    def _on_fast_mode_toggled(self, checked):
        if self.process_thread:
            self.process_thread.set_fast_mode(checked)

    def start_stream(self):
        if self.is_running:
            return
            
        cam_index = self.cam_combo.currentIndex()
        model_choice = self.model_combo.currentData()
        
        # Vidage de la queue (au cas où)
        while not self.frame_queue.empty():
            try:
                self.frame_queue.get_nowait()
            except queue.Empty:
                pass
        
        self.capture_thread = VideoCaptureThread(camera_index=cam_index)
        self.process_thread = RealtimeProcessThread(
            self.service, 
            self.settings, 
            self.reference_face,
            self.frame_queue,
            donor_image=self.donor_image,
            fast_mode=self.fast_chk.isChecked(),
            model_choice=model_choice
        )
        
        # Connections
        self.capture_thread.frame_captured.connect(self._on_frame_captured)
        self.process_thread.frame_processed.connect(self._on_frame_processed)
        
        # Démarrage
        self.capture_thread.start()
        self.process_thread.start()
        self.display_timer.start(30) # ~33fps
        
        self.is_running = True
        self.start_btn.setEnabled(False)
        self.stop_btn.setEnabled(True)
        self.cam_combo.setEnabled(False)
        self.model_combo.setEnabled(False)
        self.change_ref_btn.setEnabled(True)

    def stop_stream(self):
        if not self.is_running:
            return
            
        self.display_timer.stop()
        
        if self.capture_thread:
            self.capture_thread.stop()
            self.capture_thread.wait()
            self.capture_thread = None
            
        if self.process_thread:
            self.process_thread.stop()
            self.process_thread.wait()
            self.process_thread = None
            
        self.viewer.clear_image("Flux arrêté")
        
        self.is_running = False
        self.start_btn.setEnabled(True)
        self.stop_btn.setEnabled(False)
        self.cam_combo.setEnabled(True)
        self.model_combo.setEnabled(True)
        self.change_ref_btn.setEnabled(False)

    def _on_frame_captured(self, frame):
        # On jette l'image la plus ancienne si la file est pleine
        if self.frame_queue.full():
            try:
                self.frame_queue.get_nowait()
            except queue.Empty:
                pass
        self.frame_queue.put(frame)

    def _on_frame_processed(self, data):
        # Stocke le dernier résultat pour l'afficheur Qt
        self.current_display_data = data

    def _update_display(self):
        # Appelé par le timer Qt dans le thread principal
        if self.current_display_data:
            data = self.current_display_data
            
            # Affichage de l'image (avec le filtre pixelisé)
            self.viewer.set_image(data["image"])
            
            # Dessin des cadres interactifs de FaceInOn par-dessus
            self.viewer.set_faces(data["faces"], selected=[], scores=None, visible=True)
            
            self.current_display_data = None

    def closeEvent(self, event):
        self.stop_stream()
        event.accept()

    def _change_reference_live(self):
        # On ouvre l'explorateur de fichiers
        file, _ = QFileDialog.getOpenFileName(
            self, 
            "Choisir une nouvelle référence", 
            str(self.settings.root), 
            "Images (*.png *.jpg *.jpeg *.webp)"
        )
        
        if file and self.process_thread:
            # On charge l'image avec votre utilitaire
            image = load_image(file)
            self.donor_image = image
            # On l'envoie au thread IA
            self.process_thread.set_reference_image(image)