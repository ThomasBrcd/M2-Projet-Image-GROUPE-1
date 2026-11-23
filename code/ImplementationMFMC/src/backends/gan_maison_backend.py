"""Inférence du modèle GAN distillé maison (CustomLiteGenerator 512x512).

Ce backend exécute le générateur élève à 8 blocs AdaIN (au lieu de 9 sur SimSwap officiel),
entraîné à partir de la distillation du SimSwap 512 (voir GANMaison.ipynb).
Les dimensions des crops et de génération sont en 512x512 (alignement FFHQ).
"""
import importlib
import sys
import threading
from pathlib import Path
import cv2
import numpy as np
import torch
import torch.nn.functional as F

from ..core.errors import ModelError
from ..core.face_swap import SwapPatch
from ..core.blending import geometric_mask
from ..utils.model_manager import ModelManager
from .simswap_backend import add_official_source, choose_device, _LOAD_LOCK


class GanMaisonBackend:
    """Backend d'inférence pour le modèle CustomLiteGenerator distillé."""

    def __init__(self, settings):
        self.settings = settings
        self.size = 512  # L'élève est entraîné exclusivement en résolution 512x512
        self.notices = []
        self.parser = None

        self._cached_donor_face = None
        self._cached_donor_id = None

        manager = ModelManager(settings)
        generator_path = settings.models / "GanMaison" / "lite_generator_best.pth"
        if not generator_path.is_file():
            raise ModelError(f"Checkpoint du GAN Maison introuvable : {generator_path}")

        arcface_path = manager.require("arcface")
        if not (settings.simswap / "models/fs_networks_512.py").exists():
            raise ModelError("Sources SimSwap 512 absentes de vendor/SimSwap")

        try:
            self.torch = torch
            self.device = choose_device(torch, settings.device)
            add_official_source(settings.simswap)

            # Import de l'architecture parent SimSwap 512
            module = importlib.import_module("models.fs_networks_512")
            align_module = importlib.import_module("insightface_func.utils.face_align_ffhqandnewarc")
            self.estimate_norm = align_module.estimate_norm

            # Définition dynamique conforme au notebook d'entraînement
            class CustomLiteGenerator(module.Generator_Adain_Upsample):
                def __init__(self, style_dim=512, num_blocks=8):
                    super().__init__(
                        input_nc=3,
                        output_nc=3,
                        latent_size=style_dim,
                        n_blocks=num_blocks,
                        deep=False
                    )
                    self.style_dim = style_dim
                    self.num_blocks = num_blocks

            self.generator = CustomLiteGenerator(num_blocks=8)
            state = torch.load(generator_path, map_location="cpu", weights_only=True)
            self.generator.load_state_dict(state, strict=True)
            self.generator = self.generator.eval().requires_grad_(False).to(self.device)

            # ArcFace officiel SimSwap pour extraire l'embedding donneur (512-d L2)
            self.arcface = torch.load(arcface_path, map_location="cpu", weights_only=False)
            if not isinstance(self.arcface, torch.nn.Module):
                raise ModelError("Le checkpoint ArcFace doit contenir le module sérialisé officiel")
            self.arcface = self.arcface.eval().requires_grad_(False).to(self.device)

            self.mean = torch.tensor([.485, .456, .406], device=self.device).view(1, 3, 1, 1)
            self.std = torch.tensor([.229, .224, .225], device=self.device).view(1, 3, 1, 1)

            if settings.segmentation:
                self._load_parser(manager)

            param_count = sum(p.numel() for p in self.generator.parameters())
            self.notices.append(f"GAN Maison 512 (8 blocs, {param_count:,} params) : {self.device}")
        except ModelError:
            raise
        except Exception as exc:
            if isinstance(exc, MemoryError) or "out of memory" in str(exc).lower():
                raise ModelError(f"Mémoire VRAM insuffisante pour charger le GAN Maison 512 : {exc}") from exc
            raise ModelError(f"Échec du chargement du GAN Maison : {exc}") from exc

    def _load_parser(self, manager):
        try:
            path = manager.require("bisenet")
            with _LOAD_LOCK:
                module = importlib.import_module("parsing_model.model")
                original = module.Resnet18.init_weight
                try:
                    module.Resnet18.init_weight = lambda self: None
                    parser = module.BiSeNet(n_classes=19)
                finally:
                    module.Resnet18.init_weight = original
            state = self.torch.load(path, map_location="cpu", weights_only=True)
            parser.load_state_dict(state, strict=True)
            self.parser = parser.eval().requires_grad_(False).to(self.device)
        except Exception as exc:
            self.parser = None
            self.notices.append(f"Segmentation BiSeNet indisponible : {exc}. Utilisation du masque géométrique.")

    def _tensor(self, bgr):
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        return self.torch.from_numpy(rgb.transpose(2, 0, 1).copy()).unsqueeze(0).float().to(self.device) / 255

    def _align(self, bgr, face):
        matrix, _ = self.estimate_norm(face.landmarks, self.size, mode="ffhq")
        crop = cv2.warpAffine(bgr, matrix, (self.size, self.size), borderValue=0)
        return crop, matrix

    def swap(self, image, face, donor_image, donor_face, segmentation=True):
        """Effectue le swap de visage 512x512 via l'élève distillé."""
        warnings = []
        try:
            target, matrix = self._align(image, face)

            with torch.inference_mode():
                # Mise en cache de l'identité donneur pour maximiser le FPS en vidéo temps réel
                if self._cached_donor_face is donor_face and self._cached_donor_id is not None:
                    identity = self._cached_donor_id
                else:
                    donor, _ = self._align(donor_image, donor_face)
                    source = self._tensor(donor)
                    arc_input = F.interpolate((source - self.mean) / self.std, (112, 112), mode="nearest")
                    identity = F.normalize(self.arcface(arc_input), p=2, dim=1)
                    if identity.shape != (1, 512) or not torch.isfinite(identity).all():
                        raise ModelError("Embedding ArcFace invalide : attendu (1, 512)")
                    self._cached_donor_face = donor_face
                    self._cached_donor_id = identity

                target_tensor = self._tensor(target)
                generated = self.generator(target_tensor, identity)
                if generated.shape != target_tensor.shape or not torch.isfinite(generated).all():
                    raise ModelError("Sortie du GAN Maison invalide")

                rgb = generated[0].clamp(0, 1).cpu().numpy().transpose(1, 2, 0)
                bgr = np.rint(rgb[..., ::-1] * 255).astype(np.uint8)

                mask = geometric_mask(self.size)
                if segmentation and self.parser is not None:
                    try:
                        inp = F.interpolate((target_tensor - self.mean) / self.std, (512, 512), mode="nearest")
                        labels = self.parser(inp)[0].argmax(1)[0].cpu().numpy()
                        binary = np.isin(labels, [1, 2, 3, 4, 5, 6, 10, 11, 12, 13]).astype(np.float32)
                        if binary.sum() >= 500:
                            eroded = cv2.erode(binary, np.ones((3, 3), np.uint8), iterations=1)
                            soft = cv2.GaussianBlur(eroded, (0, 0), self.size * .015)
                            mask = mask * soft * binary
                    except Exception as exc:
                        warnings.append(f"Échec parsing : {exc}")

                return SwapPatch(bgr, mask.astype(np.float32), matrix, warnings)

        except ModelError:
            raise
        except Exception as exc:
            hint = " Libérer la VRAM ou relancer en mode CPU." if "memory" in str(exc).lower() else ""
            raise ModelError(f"Échec d'inférence GAN Maison/CUDA : {exc}.{hint}") from exc
