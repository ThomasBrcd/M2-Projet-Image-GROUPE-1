"""Interface temps réel : Capture webcam et traitement asynchrone pour FaceAnon."""
import cv2
import time
import queue
import dataclasses
import numpy as np
from collections import deque
from PySide6.QtCore import Qt, QTimer, QThread, Signal
from PySide6.QtWidgets import (QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
                               QSplitter, QPushButton, QLabel, QComboBox,
                               QCheckBox, QTableWidget, QTableWidgetItem,
                               QHeaderView, QSizePolicy)
from ..utils.image_utils import load_image
from .image_viewer import ImageViewer
from ..utils.config import Settings
from ..core.service import ProcessingService
from ..core.blending import compose
from ..core.detection import intersection_over_union
from ..core.recognition import cosine, normalized

STYLE = """
QMainWindow, QWidget { background: #101723; color: #e7edf7; font-family: 'Segoe UI'; font-size: 10pt; }
QPushButton { background: #26364c; padding: 9px 15px; border: 1px solid #415571; border-radius: 6px; }
QPushButton:hover { background: #354e6c; }
QPushButton:disabled { background: #1b2534; color: #778397; }
QPushButton#danger { background: #7c1414; font-weight: bold; }
QPushButton#primary { background: #147c61; font-weight: bold; }
QComboBox { background: #192437; padding: 5px; border: 1px solid #334157; }
QTableWidget { background: #0d1520; border: 1px solid #263347; gridline-color: #1e2f45;
               font-size: 9pt; selection-background-color: #1e3a5f; }
QTableWidget::item { padding: 4px 8px; }
QHeaderView::section { background: #172030; color: #8ab4d8; padding: 5px;
                        border: none; border-bottom: 1px solid #263347; font-weight: bold; }
"""

# ─────────────────────────── Thread capture webcam ───────────────────────────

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
                self.frame_captured.emit(frame.copy())
            else:
                self.msleep(10)
        cap.release()

    def stop(self):
        self.running = False

# ─────────────────────────── Thread traitement IA ────────────────────────────

class RealtimeProcessThread(QThread):
    frame_processed  = Signal(object)   # dict {image, faces, stats}
    identity_changed = Signal(str, float)  # (nom_fichier, score_cosinus)

    def __init__(self, service, settings, input_queue,
                 fast_mode=True, model_choice="gan_maison", parent=None):
        super().__init__(parent)
        self.service      = service
        self.settings     = settings
        self.input_queue  = input_queue
        self.fast_mode    = fast_mode
        self.model_choice = model_choice
        self.running      = False

        # Cache identité donneur (banque synthétique)
        self._current_identity_key   = None
        self._current_donor_image    = None
        self._current_donor_face     = None
        self._current_cosine_score   = 0.0
        self._needs_bank_search      = True  # Recherche UNIQUEMENT au lancement ou changement explicite

        # Suivi biométrique & spatial de la cible webcam
        self._target_embedding       = None
        self._target_bbox            = None
        self._previous_target_embedding = None
        self._manual_target_index    = None
        self._reset_requested        = False

    def set_fast_mode(self, enabled):
        self.fast_mode = enabled

    def reset_target(self):
        """Demande une réinitialisation explicite de la cible."""
        self._reset_requested = True

    def request_target_index(self, index):
        """Force la cible sur un visage spécifique cliqué à l'écran (changement explicite)."""
        self._manual_target_index = index
        self._target_embedding = None
        self._target_bbox = None
        self._needs_bank_search = True

    def _do_reset(self):
        self._previous_target_embedding = self._target_embedding
        self._target_embedding     = None
        self._target_bbox          = None
        self._manual_target_index  = None
        self._needs_bank_search    = True  # Changement explicite demandé
        self._reset_requested      = False
        print("Cible réinitialisée : en attente du nouveau visage...")

    # ── Sélection contrôlée dans la banque ──────────────────────────────────
    def _select_identite_banque(self, pipeline, face_cible):
        """Assigne l'identité donneur de la banque.
        RÈGLE STRICTE : La recherche dans toute la banque ne se produit QUE :
        1. Au lancement du flux (première cible détectée).
        2. Lors d'un changement explicite (clic 'Réinitialiser' ou clic sur un visage).
        Surtout pas en cas de perte de tracking ! On garde par défaut le meilleur
        donneur déjà trouvé sans jamais relancer de recherche."""
        # Si on a déjà un donneur actif et qu'aucun changement explicite n'a été demandé :
        # On conserve strictement le donneur sans aucune recherche
        if not self._needs_bank_search and self._current_donor_face is not None and self._current_donor_image is not None:
            return self._current_donor_face, self._current_donor_image

        entries = pipeline.bank.entries
        if not entries:
            try:
                pipeline.bank.load()
                entries = pipeline.bank.entries
            except Exception:
                pass
        if not entries:
            return None, None

        emb_cible = face_cible.embedding

        # Recherche exhaustive : calcul du cosinus pour absolument TOUTES les identités de la banque
        scored_entries = []
        for entree in entries:
            score = cosine(emb_cible, entree.face.embedding)
            scored_entries.append((score, entree))

        scored_entries.sort(key=lambda x: x[0], reverse=True)
        meilleur_score, meilleure_entree = scored_entries[0]

        # Affichage détaillé prouvant l'évaluation de 100% de la banque
        print(f"\n[IdentityBank] === Évaluation exhaustive de la banque ({len(scored_entries)}/{len(entries)} identités testées) ===")
        for rank, (s, e) in enumerate(scored_entries[:5], start=1):
            print(f"  #{rank} : {e.path.name} -> cosinus = {s:.4f}")
        print(f"  ... et {len(scored_entries) - 5} autres identités vérifiées.")
        print(f"[IdentityBank] => Identité sélectionnée : {meilleure_entree.path.name} (meilleur cosinus = {meilleur_score:.4f})\n")

        self._current_donor_image  = pipeline.bank.image(meilleure_entree)
        self._current_donor_face   = meilleure_entree.face
        self._current_identity_key = meilleure_entree.key
        self._current_cosine_score = meilleur_score

        # Verrouillage définitif : recherche désactivée pour la suite
        self._target_embedding     = normalized(face_cible.embedding)
        self._target_bbox          = face_cible.bbox
        self._previous_target_embedding = self._target_embedding
        self._needs_bank_search    = False

        self.identity_changed.emit(meilleure_entree.path.name, meilleur_score)
        return self._current_donor_face, self._current_donor_image

    def _find_target_face(self, faces):
        """Retrouve le visage correspondant à la cible verrouillée parmi les visages détectés.
        Empêche strictement de swapper une autre personne si la cible tourne la tête ou sort."""
        if not faces:
            return None, 0.0, None

        # 1. Sélection manuelle via clic souris sur la vidéo
        if self._manual_target_index is not None:
            idx = self._manual_target_index
            self._manual_target_index = None
            if idx < len(faces):
                return faces[idx], 1.0, idx

        # 2. Si aucune cible n'est encore verrouillée (ou après réinitialisation)
        if self._target_embedding is None:
            # Si plusieurs visages sont visibles et qu'on avait une cible précédente,
            # on tente de basculer sur un visage différent de l'ancien
            if self._previous_target_embedding is not None and len(faces) > 1:
                for idx, f in enumerate(faces):
                    w = f.bbox[2] - f.bbox[0]
                    h = f.bbox[3] - f.bbox[1]
                    if w >= 40 and h >= 40:
                        if cosine(f.embedding, self._previous_target_embedding) < 0.65:
                            return f, 1.0, idx

            # Sinon, on prend le premier visage de taille suffisante
            for idx, f in enumerate(faces):
                w = f.bbox[2] - f.bbox[0]
                h = f.bbox[3] - f.bbox[1]
                if w >= 40 and h >= 40:
                    return f, 1.0, idx
            return faces[0], 1.0, 0

        # 3. Cible déjà verrouillée : suivi biométrique + spatial
        meilleur_visage = None
        meilleur_score = -2.0
        meilleur_cos = 0.0
        meilleur_idx = None

        for idx, f in enumerate(faces):
            sim_cos = cosine(f.embedding, self._target_embedding)
            iou = intersection_over_union(f.bbox, self._target_bbox) if self._target_bbox is not None else 0.0
            score_combine = sim_cos + 0.3 * iou

            if score_combine > meilleur_score:
                meilleur_score = score_combine
                meilleur_cos = sim_cos
                meilleur_visage = f
                meilleur_idx = idx

        if meilleur_visage is None:
            return None, 0.0, None

        # Vérification des critères de correspondance :
        # - Cosinus >= 0.38 (même personne)
        # - OU Cosinus >= 0.28 avec continuité spatiale IoU >= 0.15 (rotation de tête / inclinaison)
        iou_best = intersection_over_union(meilleur_visage.bbox, self._target_bbox) if self._target_bbox is not None else 0.0
        est_valide = (meilleur_cos >= 0.38) or (meilleur_cos >= 0.28 and iou_best >= 0.15)

        if est_valide:
            # Mise à jour positionnelle
            self._target_bbox = meilleur_visage.bbox
            # Mise à jour douce de l'embedding (EMA) pour absorber les changements d'éclairage/angle sans dérive
            try:
                self._target_embedding = normalized(0.92 * self._target_embedding + 0.08 * meilleur_visage.embedding)
            except Exception:
                pass
            return meilleur_visage, meilleur_cos, meilleur_idx

        # Aucun visage ne correspond à la cible -> on refuse de swapper
        return None, meilleur_cos, None

    # ── Boucle principale ──────────────────────────────────────────────────
    def run(self):
        self.running = True
        print(f"Chargement du pipeline (InsightFace + Modèle : {self.model_choice})...")

        if self.model_choice == "simswap512":
            cfg      = dataclasses.replace(self.settings, crop_size=512)
            pipeline = self.service.pipeline(cfg, swapper_backend="simswap")
            print("Générateur actif : SimSwap 512 officiel")
        elif self.model_choice == "simswap224":
            cfg      = dataclasses.replace(self.settings, crop_size=224)
            pipeline = self.service.pipeline(cfg, swapper_backend="simswap")
            print("Générateur actif : SimSwap 224 officiel")
        else:
            cfg      = dataclasses.replace(self.settings, crop_size=512)
            pipeline = self.service.pipeline(cfg, swapper_backend="gan_maison")
            print("Générateur actif : GAN Maison 512 (Élève distillé 8 blocs)")

        try:
            pipeline.bank.load()
            print(f"Banque chargée : {len(pipeline.bank.entries)} identité(s)")
        except Exception as exc:
            print(f"Attention — banque inaccessible : {exc}")

        print("Modèles prêts pour le rendu temps réel !")

        # Compteur FPS côté thread
        fps_window: deque = deque(maxlen=30)

        while self.running:
            if self._reset_requested:
                self._do_reset()

            try:
                frame = self.input_queue.get(timeout=0.1)
            except queue.Empty:
                continue

            t_frame_start = time.perf_counter()

            processed_frame = frame.copy()
            faces = []
            t_detect = t_swap = 0.0
            swap_done = False
            sim_cible = 0.0
            target_idx = None
            tracking_statut = "En attente" if self._target_embedding is None else "Perdu"

            try:
                # ── Détection ──────────────────────────────────────────
                t0 = time.perf_counter()
                faces = pipeline.recognizer.detect(processed_frame)
                t_detect = (time.perf_counter() - t0) * 1000  # ms

                use_segmentation = (not self.fast_mode) and self.settings.segmentation

                # ── Recherche ciblée du sujet ──────────────────────────
                face_cible, sim_cible, target_idx = self._find_target_face(faces)

                if face_cible is not None:
                    donor_face, donor_image = self._select_identite_banque(pipeline, face_cible)
                    if donor_face is not None and donor_image is not None:
                        t0 = time.perf_counter()
                        patch = pipeline.swapper.swap(
                            processed_frame,
                            face_cible,
                            donor_image,
                            donor_face,
                            segmentation=use_segmentation
                        )
                        processed_frame, _ = compose(
                            processed_frame,
                            patch,
                            protected_faces=(),
                            photometric=self.settings.photometric
                        )
                        t_swap = (time.perf_counter() - t0) * 1000  # ms
                        swap_done = True
                        tracking_statut = "Suivi actif"

            except Exception as exc:
                print(f"Erreur IA temps réel: {exc}")

            # ── Calcul FPS glissant ────────────────────────────────────
            t_now = time.perf_counter()
            fps_window.append(t_now)
            if len(fps_window) >= 2:
                fps = (len(fps_window) - 1) / (fps_window[-1] - fps_window[0])
            else:
                fps = 0.0

            t_total = (t_now - t_frame_start) * 1000  # ms

            stats = {
                "fps":             fps,
                "t_total_ms":      t_total,
                "t_detect_ms":     t_detect,
                "t_swap_ms":       t_swap,
                "nb_visages":      len(faces),
                "swap_actif":      swap_done,
                "tracking_statut": tracking_statut,
                "sim_cible":       sim_cible,
                "target_index":    target_idx,
                "cosinus_donneur": self._current_cosine_score,
                "identite":        (self._current_identity_key or "—"),
            }

            self.frame_processed.emit({
                "image": processed_frame,
                "faces": faces,
                "stats": stats,
            })

    def stop(self):
        self.running = False

# ─────────────────────────── Fenêtre principale ──────────────────────────────

class RealtimeWindow(QMainWindow):
    def __init__(self, service, settings, parent=None):
        super().__init__(parent)
        self.setWindowTitle("FaceAnon — Temps Réel")
        self.resize(1200, 740)
        self.setStyleSheet(STYLE)

        self.service  = service
        self.settings = settings
        self.show_boxes = True

        self._build_ui()

        self.frame_queue        = queue.Queue(maxsize=2)
        self.capture_thread     = None
        self.process_thread     = None
        self.current_display_data = None
        self.is_running         = False

        self.display_timer = QTimer(self)
        self.display_timer.timeout.connect(self._update_display)

    # ── Construction de l'IHM ─────────────────────────────────────────────
    def _build_ui(self):
        root = QWidget()
        self.setCentralWidget(root)
        root_layout = QVBoxLayout(root)
        root_layout.setContentsMargins(8, 8, 8, 8)

        # ── Header ────────────────────────────────────────────────────
        header = QHBoxLayout()
        title = QLabel("Flux Vidéo en Direct")
        title.setStyleSheet("font-size: 15pt; font-weight: bold; color: #65e1b4;")
        header.addWidget(title)

        self.cam_combo = QComboBox()
        self.cam_combo.addItems(["Caméra 0", "Caméra 1", "Caméra 2"])
        header.addWidget(QLabel("Source :"))
        header.addWidget(self.cam_combo)

        self.model_combo = QComboBox()
        self.model_combo.addItem("GAN Maison 512 (Élève distillé)", "gan_maison")
        self.model_combo.addItem("SimSwap 224 (Officiel)",           "simswap224")
        self.model_combo.addItem("SimSwap 512 (Officiel)",           "simswap512")
        header.addWidget(QLabel("Modèle :"))
        header.addWidget(self.model_combo)

        header.addStretch()
        root_layout.addLayout(header)

        # ── Corps : vidéo à gauche, tableau à droite ───────────────────
        splitter = QSplitter(Qt.Horizontal)

        # Viewer
        self.viewer = ImageViewer("Le flux démarrera ici...")
        splitter.addWidget(self.viewer)

        # Panneau droit : identité + tableau de perf
        right_panel = QWidget()
        right_layout = QVBoxLayout(right_panel)
        right_layout.setContentsMargins(6, 0, 0, 0)

        self.identity_label = QLabel("Identité active : —")
        self.identity_label.setStyleSheet(
            "color: #a0c8ff; font-style: italic; padding: 4px 0; font-size: 9pt;")
        self.identity_label.setWordWrap(True)
        right_layout.addWidget(self.identity_label)

        self.reset_target_btn = QPushButton("🎯 Réinitialiser la cible")
        self.reset_target_btn.setToolTip("Oublie la cible actuelle et verrouille le prochain visage détecté")
        self.reset_target_btn.setEnabled(False)
        self.reset_target_btn.clicked.connect(self._reset_target)
        right_layout.addWidget(self.reset_target_btn)

        # Tableau de performances
        perf_title = QLabel("Performances en temps réel")
        perf_title.setStyleSheet("font-weight: bold; color: #65e1b4; margin-top: 6px;")
        right_layout.addWidget(perf_title)

        self._perf_table = QTableWidget()
        self._perf_table.setColumnCount(2)
        self._perf_table.setHorizontalHeaderLabels(["Métrique", "Valeur"])
        self._perf_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.Stretch)
        self._perf_table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeToContents)
        self._perf_table.verticalHeader().setVisible(False)
        self._perf_table.setEditTriggers(QTableWidget.NoEditTriggers)
        self._perf_table.setSelectionMode(QTableWidget.NoSelection)
        self._perf_table.setFocusPolicy(Qt.NoFocus)
        self._perf_table.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Fixed)

        # Lignes du tableau (ordre d'affichage)
        self._perf_rows = [
            ("FPS",                 "—"),
            ("Temps total (ms)",    "—"),
            ("Détection (ms)",      "—"),
            ("Swap (ms)",           "—"),
            ("Visages détectés",    "—"),
            ("Suivi cible",         "—"),
            ("Similarité cible",    "—"),
            ("Score donneur (cos)", "—"),
        ]
        self._perf_table.setRowCount(len(self._perf_rows))
        for row, (label, val) in enumerate(self._perf_rows):
            self._perf_table.setItem(row, 0, QTableWidgetItem(label))
            item_val = QTableWidgetItem(val)
            item_val.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
            self._perf_table.setItem(row, 1, item_val)
        self._perf_table.resizeRowsToContents()
        # Hauteur fixe = nb lignes × hauteur de ligne + en-tête
        row_h = self._perf_table.rowHeight(0)
        header_h = self._perf_table.horizontalHeader().height()
        self._perf_table.setFixedHeight(
            len(self._perf_rows) * row_h + header_h + 8)

        right_layout.addWidget(self._perf_table)
        right_layout.addStretch()
        right_panel.setFixedWidth(280)
        splitter.addWidget(right_panel)

        splitter.setStretchFactor(0, 1)
        splitter.setStretchFactor(1, 0)
        root_layout.addWidget(splitter, 1)

        # ── Barre de contrôles ────────────────────────────────────────
        controls = QHBoxLayout()
        self.start_btn = QPushButton("Démarrer la capture")
        self.start_btn.setObjectName("primary")
        self.stop_btn  = QPushButton("Arrêter")
        self.stop_btn.setObjectName("danger")
        self.stop_btn.setEnabled(False)

        self.fast_chk = QCheckBox("Mode rapide (désactive BiSeNet)")
        self.fast_chk.setToolTip("Désactive le parsing BiSeNet pour un flux vidéo fluide")
        self.fast_chk.setChecked(True)
        self.fast_chk.toggled.connect(self._on_fast_mode_toggled)

        controls.addWidget(self.start_btn)
        controls.addWidget(self.stop_btn)
        controls.addWidget(self.fast_chk)

        self.toggle_boxes_btn = QPushButton("🔲 Masquer les cadres")
        self.toggle_boxes_btn.setToolTip("Affiche ou masque les rectangles de détection sur les visages")
        self.toggle_boxes_btn.clicked.connect(self._toggle_boxes)
        controls.addWidget(self.toggle_boxes_btn)

        controls.addStretch()
        root_layout.addLayout(controls)

        self.start_btn.clicked.connect(self.start_stream)
        self.stop_btn.clicked.connect(self.stop_stream)

    # ── Slots ─────────────────────────────────────────────────────────────
    def _toggle_boxes(self):
        """Active ou désactive l'affichage des cadres de détection sur le viewer."""
        self.show_boxes = not self.show_boxes
        if self.show_boxes:
            self.toggle_boxes_btn.setText("🔲 Masquer les cadres")
        else:
            self.toggle_boxes_btn.setText("🔲 Afficher les cadres")
            self.viewer.set_faces([], selected=[], scores=None, visible=False)

    def _on_fast_mode_toggled(self, checked):
        if self.process_thread:
            self.process_thread.set_fast_mode(checked)

    def _reset_target(self):
        if self.process_thread:
            self.process_thread.reset_target()
            self.identity_label.setText("Cible réinitialisée : en attente du nouveau visage…")

    def _on_face_clicked(self, index):
        """Permet à l'utilisateur de cliquer directement sur un visage à l'écran pour le cibler."""
        if self.process_thread and self.is_running:
            self.process_thread.request_target_index(index)
            self.identity_label.setText(f"Visage {index+1} ciblé : recherche de l'identité correspondante…")

    def _on_identity_changed(self, nom_fichier, score):
        self.identity_label.setText(
            f"Identité active : {nom_fichier}\n(cosinus = {score:.3f})")

    def _on_frame_captured(self, frame):
        if self.frame_queue.full():
            try:
                self.frame_queue.get_nowait()
            except queue.Empty:
                pass
        self.frame_queue.put(frame)

    def _on_frame_processed(self, data):
        self.current_display_data = data

    def _update_display(self):
        if not self.current_display_data:
            return
        data = self.current_display_data
        self.current_display_data = None

        s = data.get("stats", {})
        target_idx = s.get("target_index")
        selected = [target_idx] if (target_idx is not None and s.get("tracking_statut") == "Suivi actif") else []

        self.viewer.set_image(data["image"])
        if self.show_boxes:
            self.viewer.set_faces(data["faces"], selected=selected, scores=None, visible=True)
        else:
            self.viewer.set_faces([], selected=[], scores=None, visible=False)

        # Mise à jour du tableau de perf
        tracking_statut = s.get("tracking_statut", "—")
        sim_val = s.get("sim_cible", 0.0)
        if tracking_statut == "Suivi actif":
            sim_str = f"{sim_val:.2f}"
        elif sim_val > 0.0:
            sim_str = f"{sim_val:.2f} (faible)"
        else:
            sim_str = "—"

        valeurs = [
            f"{s.get('fps', 0.0):.1f}",
            f"{s.get('t_total_ms', 0.0):.1f}",
            f"{s.get('t_detect_ms', 0.0):.1f}",
            f"{s.get('t_swap_ms', 0.0):.1f}",
            str(s.get("nb_visages", 0)),
            tracking_statut,
            sim_str,
            f"{s.get('cosinus_donneur', 0.0):.3f}" if s.get("cosinus_donneur", 0.0) != 0.0 else "—",
        ]
        from PySide6.QtGui import QColor
        for row, valeur in enumerate(valeurs):
            item = self._perf_table.item(row, 1)
            if item:
                item.setText(valeur)
                # Coloration FPS
                if row == 0:
                    fps = s.get("fps", 0.0)
                    color = "#65e1b4" if fps >= 20 else "#f0c040" if fps >= 10 else "#e05050"
                    item.setForeground(QColor(color))
                elif row == 5:
                    # Coloration Suivi cible
                    if tracking_statut == "Suivi actif":
                        item.setForeground(QColor("#65e1b4"))
                    elif tracking_statut == "En attente":
                        item.setForeground(QColor("#f0c040"))
                    else:
                        item.setForeground(QColor("#e05050"))
                else:
                    item.setForeground(QColor("#e7edf7"))

    # ── Démarrage / arrêt du flux ─────────────────────────────────────────
    def start_stream(self):
        if self.is_running:
            return
        cam_index    = self.cam_combo.currentIndex()
        model_choice = self.model_combo.currentData()

        while not self.frame_queue.empty():
            try:
                self.frame_queue.get_nowait()
            except queue.Empty:
                pass

        self.capture_thread = VideoCaptureThread(camera_index=cam_index)
        self.process_thread = RealtimeProcessThread(
            self.service, self.settings, self.frame_queue,
            fast_mode=self.fast_chk.isChecked(),
            model_choice=model_choice
        )

        self.capture_thread.frame_captured.connect(self._on_frame_captured)
        self.process_thread.frame_processed.connect(self._on_frame_processed)
        self.process_thread.identity_changed.connect(self._on_identity_changed)
        self.viewer.faceClicked.connect(self._on_face_clicked)

        self.capture_thread.start()
        self.process_thread.start()
        self.display_timer.start(30)  # ~33 fps UI

        self.is_running = True
        self.start_btn.setEnabled(False)
        self.stop_btn.setEnabled(True)
        self.cam_combo.setEnabled(False)
        self.model_combo.setEnabled(False)
        self.reset_target_btn.setEnabled(True)
        self.identity_label.setText("Identité active : en attente du premier visage…")

    def stop_stream(self):
        if not self.is_running:
            return
        self.display_timer.stop()

        try:
            self.viewer.faceClicked.disconnect(self._on_face_clicked)
        except Exception:
            pass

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
        self.reset_target_btn.setEnabled(False)
        self.identity_label.setText("Identité active : —")

        # Remise à zéro du tableau
        for row in range(self._perf_table.rowCount()):
            item = self._perf_table.item(row, 1)
            if item:
                item.setText("—")

    def closeEvent(self, event):
        self.stop_stream()
        event.accept()
