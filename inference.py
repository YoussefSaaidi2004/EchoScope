"""Pipeline d'inférence BUS-UCLM.

- Classification : ANN hiérarchique ResNet-18 (normal / bénin / malin), avec les seuils
  calibrés sur la validation (lus dans run_summary.json).
- Segmentation   : U-Net, puis raffinement par l'agent DQN-RL.

Les architectures et les prétraitements reprennent exactement ceux du notebook
BUS_UCLM_Final_RL_ANN_Lab.
"""
import base64
import io
import json
import threading
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torchvision import models, transforms

CLASS_NAMES = ["normal", "benign", "malignant"]
ACTION_NAMES = ["STOP", "DILATE", "DILATE_X2", "ERODE", "ERODE_X2", "OPEN", "CLOSE"]
N_ACTIONS = len(ACTION_NAMES)
RL_SIZE = 64
OVERLAY_SIZE = 512

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

# Couleurs (RGB) des contours renvoyés au navigateur
COLOR_UNET = (214, 51, 108)
COLOR_RL = (232, 162, 0)

REQUIRED_FILES = [
    "ann_hierarchical_resnet18.pt",
    "unet_best_with_threshold.pt",
    "dqn_best_with_actions.pt",
    "run_summary.json",
]


# --------------------------------------------------------------------------- #
# Architectures (identiques au notebook)
# --------------------------------------------------------------------------- #
class DoubleConv(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.net(x)


class UNet(nn.Module):
    def __init__(self, in_ch=1, out_ch=1, base=32):
        super().__init__()
        self.pool = nn.MaxPool2d(2)
        self.e1 = DoubleConv(in_ch, base)
        self.e2 = DoubleConv(base, base * 2)
        self.e3 = DoubleConv(base * 2, base * 4)
        self.e4 = DoubleConv(base * 4, base * 8)
        self.mid = DoubleConv(base * 8, base * 16)
        self.u4 = nn.ConvTranspose2d(base * 16, base * 8, 2, 2)
        self.d4 = DoubleConv(base * 16, base * 8)
        self.u3 = nn.ConvTranspose2d(base * 8, base * 4, 2, 2)
        self.d3 = DoubleConv(base * 8, base * 4)
        self.u2 = nn.ConvTranspose2d(base * 4, base * 2, 2, 2)
        self.d2 = DoubleConv(base * 4, base * 2)
        self.u1 = nn.ConvTranspose2d(base * 2, base, 2, 2)
        self.d1 = DoubleConv(base * 2, base)
        self.out = nn.Conv2d(base, out_ch, 1)

    def forward(self, x):
        a = self.e1(x)
        b = self.e2(self.pool(a))
        c = self.e3(self.pool(b))
        d = self.e4(self.pool(c))
        z = self.mid(self.pool(d))
        z = self.d4(torch.cat([self.u4(z), d], 1))
        z = self.d3(torch.cat([self.u3(z), c], 1))
        z = self.d2(torch.cat([self.u2(z), b], 1))
        z = self.d1(torch.cat([self.u1(z), a], 1))
        return self.out(z)


class ResNet18FeatureExtractor(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = models.resnet18(weights=None)
        self.out_features = self.net.fc.in_features
        self.net.fc = nn.Identity()

    def forward(self, x):
        return self.net(x)


class HierarchicalResNet18(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = ResNet18FeatureExtractor()
        d = self.backbone.out_features
        self.tumor_head = nn.Sequential(nn.Dropout(0.35), nn.Linear(d, 2))
        self.malignancy_head = nn.Sequential(nn.Dropout(0.35), nn.Linear(d, 2))

    def forward(self, x):
        z = self.backbone(x)
        return self.tumor_head(z), self.malignancy_head(z)


class QNet(nn.Module):
    def __init__(self, n_actions=N_ACTIONS):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, stride=2, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.BatchNorm2d(64), nn.ReLU(inplace=True),
            nn.Conv2d(64, 128, 3, stride=2, padding=1), nn.BatchNorm2d(128), nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, 3, stride=2, padding=1), nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1), nn.Flatten(),
        )
        self.head = nn.Sequential(nn.Linear(128, 128), nn.ReLU(inplace=True), nn.Linear(128, n_actions))

    def forward(self, x):
        return self.head(self.features(x))


# --------------------------------------------------------------------------- #
# Actions morphologiques de l'agent RL (identiques au notebook)
# --------------------------------------------------------------------------- #
def dilate(mask, iterations=1):
    x = mask
    for _ in range(iterations):
        x = F.max_pool2d(F.pad(x, (1, 1, 1, 1), value=0), 3, stride=1)
    return (x > 0.5).float()


def erode(mask, iterations=1):
    x = mask
    for _ in range(iterations):
        x = -F.max_pool2d(F.pad(-x, (1, 1, 1, 1), value=0), 3, stride=1)
    return (x > 0.5).float()


def apply_actions(mask, actions):
    out = mask.clone()
    for action in range(1, N_ACTIONS):
        sel = torch.where(actions == action)[0]
        if len(sel) == 0:
            continue
        m = mask[sel]
        if action == 1:
            refined = dilate(m, 1)
        elif action == 2:
            refined = dilate(m, 2)
        elif action == 3:
            refined = erode(m, 1)
        elif action == 4:
            refined = erode(m, 2)
        elif action == 5:
            refined = dilate(erode(m, 1), 1)
        else:
            refined = erode(dilate(m, 1), 1)
        out[sel] = refined
    return out


@torch.no_grad()
def encode_state(img, prob, current):
    img_s = F.interpolate(img, size=(RL_SIZE, RL_SIZE), mode="bilinear", align_corners=False)
    prob_s = F.interpolate(prob, size=(RL_SIZE, RL_SIZE), mode="bilinear", align_corners=False)
    cur_s = F.interpolate(current, size=(RL_SIZE, RL_SIZE), mode="nearest")
    state = torch.cat([img_s, prob_s, cur_s], dim=1).clamp(0, 1)
    return torch.round(state * 255).to(torch.uint8)


# --------------------------------------------------------------------------- #
# Utilitaires
# --------------------------------------------------------------------------- #
def _torch_load(path, device):
    """Charge un checkpoint. Tente d'abord weights_only=True (plus sûr)."""
    try:
        return torch.load(path, map_location=device, weights_only=True)
    except TypeError:  # anciennes versions de PyTorch
        return torch.load(path, map_location=device)
    except Exception:  # checkpoint contenant des objets non standard (tes propres fichiers)
        return torch.load(path, map_location=device, weights_only=False)


# --------------------------------------------------------------------------- #
# Pipeline
# --------------------------------------------------------------------------- #
class BUSPipeline:
    def __init__(self, models_dir, device=None):
        models_dir = Path(models_dir)
        missing = [f for f in REQUIRED_FILES if not (models_dir / f).is_file()]
        if missing:
            raise FileNotFoundError(
                f"Fichiers manquants dans {models_dir} : {', '.join(missing)}. "
                "Copie-les depuis le dossier de sortie du notebook (voir README)."
            )

        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self._lock = threading.Lock()

        with open(models_dir / "run_summary.json", encoding="utf-8") as f:
            summary = json.load(f)
        self.tumor_threshold = float(summary["tumor_threshold_ann_validation"]["threshold"])
        self.malignant_threshold = float(summary["malignant_threshold_validation"]["threshold"])

        # ANN hiérarchique
        ann_ckpt = _torch_load(models_dir / "ann_hierarchical_resnet18.pt", self.device)
        self.ann_size = int(ann_ckpt.get("image_size", 224))
        self.ann = HierarchicalResNet18()
        self.ann.load_state_dict(ann_ckpt["state_dict"])
        self.ann.to(self.device).eval()
        self.eval_tf = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(ann_ckpt.get("imagenet_mean", IMAGENET_MEAN),
                                 ann_ckpt.get("imagenet_std", IMAGENET_STD)),
        ])

        # U-Net
        unet_ckpt = _torch_load(models_dir / "unet_best_with_threshold.pt", self.device)
        self.seg_size = int(unet_ckpt.get("image_size", 256))
        self.unet_threshold = float(unet_ckpt["threshold"])
        base = int(summary.get("config", {}).get("UNET_BASE_CHANNELS", 32))
        self.unet = UNet(base=base)
        self.unet.load_state_dict(unet_ckpt["state_dict"])
        self.unet.to(self.device).eval()

        # DQN
        dqn_ckpt = _torch_load(models_dir / "dqn_best_with_actions.pt", self.device)
        self.rl_steps = int(dqn_ckpt.get("rl_steps", 4))
        self.qnet = QNet()
        self.qnet.load_state_dict(dqn_ckpt["state_dict"])
        self.qnet.to(self.device).eval()

    # ----------------------------------------------------------------------- #
    def info(self):
        return {
            "device": str(self.device),
            "tumor_threshold": self.tumor_threshold,
            "malignant_threshold": self.malignant_threshold,
            "unet_threshold": self.unet_threshold,
            "rl_steps": self.rl_steps,
        }

    @torch.no_grad()
    def _classify(self, rgb_img):
        x = self.eval_tf(rgb_img).unsqueeze(0).to(self.device)
        t1, m1 = self.ann(x)
        t2, m2 = self.ann(torch.flip(x, dims=[3]))  # TTA horizontale, comme dans le notebook
        p_t = 0.5 * (torch.softmax(t1, 1)[:, 1] + torch.softmax(t2, 1)[:, 1])
        p_m = 0.5 * (torch.softmax(m1, 1)[:, 1] + torch.softmax(m2, 1)[:, 1])
        return float(p_t.item()), float(p_m.item())

    @torch.no_grad()
    def _refine(self, img, prob):
        current = (prob >= self.unet_threshold).float()
        done = torch.zeros(1, dtype=torch.bool, device=self.device)
        steps = 0
        for step in range(self.rl_steps):
            state = encode_state(img, prob, current)
            action = self.qnet(state.float() / 255.0).argmax(1)
            action = torch.where(done, torch.zeros_like(action), action)
            next_mask = apply_actions(current, action)
            next_mask = torch.where(done[:, None, None, None], current, next_mask)
            steps += int(((~done) & (action != 0)).sum().item())
            done = done | (action == 0) | (step == self.rl_steps - 1)
            current = next_mask
            if bool(done.all()):
                break
        return current, steps

    @torch.no_grad()
    def _mask_to_png(self, mask, color):
        """Masque [1,1,H,W] -> PNG RGBA transparent avec contour seul, en data URL."""
        m = F.interpolate(mask, size=(OVERLAY_SIZE, OVERLAY_SIZE), mode="nearest")
        edge = (m - erode(m, 2)).clamp(0, 1)
        e_np = edge[0, 0].cpu().numpy() > 0.5
        rgba = np.zeros((OVERLAY_SIZE, OVERLAY_SIZE, 4), dtype=np.uint8)
        rgba[e_np] = (*color, 255)
        buf = io.BytesIO()
        Image.fromarray(rgba).save(buf, format="PNG")
        return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")

    # ----------------------------------------------------------------------- #
    def predict(self, data: bytes) -> dict:
        t0 = time.perf_counter()
        image = Image.open(io.BytesIO(data))
        image.load()

        gray = image.convert("L").resize((self.seg_size, self.seg_size), Image.Resampling.BILINEAR)
        rgb = image.convert("RGB").resize((self.ann_size, self.ann_size), Image.Resampling.BILINEAR)

        with self._lock:
            # Classification (ANN) avec seuils de validation
            p_tumor, p_malignant = self._classify(rgb)
            if p_tumor >= self.tumor_threshold:
                label = "malignant" if p_malignant >= self.malignant_threshold else "benign"
            else:
                label = "normal"

            # Segmentation : U-Net puis U-Net + DQN-RL
            xs = torch.from_numpy(np.asarray(gray, dtype=np.uint8).copy())[None, None]
            xs = xs.to(self.device).float() / 255.0
            with torch.no_grad():
                prob = torch.sigmoid(self.unet(xs))
            unet_mask = (prob >= self.unet_threshold).float()
            rl_mask, n_steps = self._refine(xs, prob)

            masks = {
                "unet": self._mask_to_png(unet_mask, COLOR_UNET),
                "rl": self._mask_to_png(rl_mask, COLOR_RL),
            }
            area = {
                "unet": float(unet_mask.mean().item() * 100.0),
                "rl": float(rl_mask.mean().item() * 100.0),
            }

        return {
            "label": label,
            "tumor_detected": label != "normal",
            "p_tumor": p_tumor,
            "p_malignant_if_tumor": p_malignant,
            "thresholds": {
                "tumor": self.tumor_threshold,
                "malignant": self.malignant_threshold,
            },
            "masks": masks,
            "lesion_area_pct": area,
            "rl_steps": n_steps,
            "inference_ms": round((time.perf_counter() - t0) * 1000.0),
        }
