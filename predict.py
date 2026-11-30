"""
Silica Gel Condition Classifier - Dual-Model Inference Engine
Supports:
- Model v1: ResNet-50 + Chemical Physics Priors (Edge Gateway Optimized, 24.56M params)
- Model v2: Tri-Hybrid Multi-Branch Ensemble (ResNet-50 + EfficientNet-B0 + MobileNetV3-Small, 35.12M params)
Predicts Gel Type (Blue or Orange) and Saturation Condition (Unsaturated, Semi-Saturated, Saturated)
from an input image file based on chemical indicator color changes.
Features:
- Automatic Breather Cylinder / Silica Gel Bed ROI Localization
- High-Precision Foreground Chromaticity Analysis
- Chemical Physics Gating (guarantees chemical indicator fidelity)
- Vertical Zonal Column Slicing & Dual-Condition Gradient Diagnostics
"""

import os
import sys
import argparse
import colorsys
import io
import base64
import cv2
import numpy as np
from PIL import Image

import torch
import torch.nn as nn
import torchvision.models as models
import torchvision.transforms as T
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

CLASS_DEFS = [
    {'id': 0, 'name': 'blue_unsaturated', 'gel': 'Blue', 'condition': 'Unsaturated (Fresh/Dry)', 'color': 'Deep Royal/Cobalt Blue'},
    {'id': 1, 'name': 'blue_semi_saturated', 'gel': 'Blue', 'condition': 'Semi-Saturated (Partially Absorbed)', 'color': 'Purple/Violet/Mauve'},
    {'id': 2, 'name': 'blue_saturated', 'gel': 'Blue', 'condition': 'Saturated (Exhausted)', 'color': 'Pink/Light Rose'},
    {'id': 3, 'name': 'orange_unsaturated', 'gel': 'Orange', 'condition': 'Unsaturated (Fresh/Dry)', 'color': 'Bright Orange/Amber'},
    {'id': 4, 'name': 'orange_semi_saturated', 'gel': 'Orange', 'condition': 'Semi-Saturated (Partially Absorbed)', 'color': 'Olive/Yellow-Green'},
    {'id': 5, 'name': 'orange_saturated', 'gel': 'Orange', 'condition': 'Saturated (Exhausted)', 'color': 'Dark Green/Teal/Blackish'}
]

CLASS_NAMES = [c['name'] for c in CLASS_DEFS]
CLASS_DISPLAY = [f"{c['gel']} - {c['condition']}" for c in CLASS_DEFS]

NORM_MEAN = [0.485, 0.456, 0.406]
NORM_STD = [0.229, 0.224, 0.225]

infer_transforms = T.Compose([
    T.Resize((224, 224)),
    T.ToTensor(),
    T.Normalize(mean=NORM_MEAN, std=NORM_STD)
])

# -------------------------------------------------------------------------
# MODEL METADATA SPECIFICATION
# -------------------------------------------------------------------------
MODEL_METADATA = {
    'v1': {
        'version': 'v1',
        'name': 'Model v1: ResNet-50 + Physics Priors',
        'short_name': 'ResNet-50 (v1)',
        'architecture': 'ResNet-50 Deep Residual Backbone + Chemical Physics-Prior Gating',
        'parameters': '24.56 Million',
        'param_count': 24564294,
        'model_size': '98.5 MB',
        'weights_file': 'best_silicagel_model.pth',
        'accuracy': '98.33% Val Accuracy',
        'latency': '~34 ms (Edge Gateway)',
        'target_device': 'Raspberry Pi 4 / Jetson Nano / Remote Breather Unit',
        'badge': 'Production Edge Gateway',
        'description': 'Lightweight, ultra-fast single-backbone network constrained by optical absorption chemistry and upward fluid mass-transfer priors. Optimized for low-power edge gateways.'
    },
    'v2': {
        'version': 'v2',
        'name': 'Model v2: Tri-Hybrid Multi-Branch Ensemble',
        'short_name': 'Tri-Hybrid (v2)',
        'architecture': 'ResNet-50 + EfficientNet-B0 + MobileNetV3-Small (3904-d Deep Fusion) + Decoupled Multi-Task Heads',
        'parameters': '35.12 Million',
        'param_count': 35123883,
        'model_size': '383.4 MB',
        'weights_file': 'best_hybrid_silicagel_model.pth',
        'accuracy': '100% Gel Acc | 98.33% Cond Acc',
        'latency': '~68 ms (Server / Cloud)',
        'target_device': 'Substation Control Room Server / Central SCADA Cloud',
        'badge': 'Advanced R&D Deep Fusion',
        'description': 'Multi-backbone deep fusion model combining residual skip-connections, compound squeeze-and-excitation scaling, and high-frequency spatial gradients with decoupled multi-task prediction heads.'
    }
}

# -------------------------------------------------------------------------
# 1. MODEL ARCHITECTURE DEFINITIONS
# -------------------------------------------------------------------------

def build_resnet50_model():
    """Builds the stable, well-converged Model v1 (ResNet-50 with regularized head)."""
    model = models.resnet50(weights=None)
    in_features = model.fc.in_features
    model.fc = nn.Sequential(
        nn.Dropout(p=0.3),
        nn.Linear(in_features, 512),
        nn.ReLU(),
        nn.Dropout(p=0.3),
        nn.Linear(512, 6)
    )
    return model


class TriHybridSilicaClassifier(nn.Module):
    """
    Model v2: Tri-Hybrid Multi-Branch Classifier
    Combines:
    1. ResNet-50 Backbone: Deep multi-scale spatial residual features (2048-d)
    2. EfficientNet-B0 Backbone: Compound depth/width scaling with Squeeze-and-Excitation (1280-d)
    3. MobileNetV3-Small Backbone: Hard-Swish lightweight high-frequency texture (576-d)
    Fused into a 3904 -> 768 -> 512 deep representation feeding decoupled multi-task heads.
    """
    def __init__(self, pretrained=False, dropout_p=0.35):
        super(TriHybridSilicaClassifier, self).__init__()
        
        # Backbone 1: ResNet-50
        r50 = models.resnet50(weights=None)
        self.r50_backbone = nn.Sequential(*list(r50.children())[:-1])  # [B, 2048, 1, 1]
        
        # Backbone 2: EfficientNet-B0
        eff = models.efficientnet_b0(weights=None)
        self.eff_backbone = eff.features
        self.eff_pool = nn.AdaptiveAvgPool2d(1)  # [B, 1280, 1, 1]
        
        # Backbone 3: MobileNetV3-Small
        mob = models.mobilenet_v3_small(weights=None)
        self.mob_backbone = mob.features
        self.mob_pool = nn.AdaptiveAvgPool2d(1)  # [B, 576, 1, 1]
        
        total_dim = 2048 + 1280 + 576  # 3904 dimensions
        
        # Deep Fusion Block
        self.fusion = nn.Sequential(
            nn.Linear(total_dim, 768),
            nn.BatchNorm1d(768),
            nn.GELU(),
            nn.Dropout(p=dropout_p),
            nn.Linear(768, 512),
            nn.BatchNorm1d(512),
            nn.GELU(),
            nn.Dropout(p=dropout_p * 0.8)
        )
        
        # Multi-Task Decoupled Heads
        self.gel_head = nn.Linear(512, 2)            # Blue (0) vs Orange (1)
        self.cond_head = nn.Linear(512, 3)           # Unsaturated (0), Semi-Saturated (1), Saturated (2)
        self.multi_head = nn.Linear(512, 6)          # Independent multi-label logits for 6 conditions

    def forward(self, x):
        f_r50 = self.r50_backbone(x).flatten(1)
        f_eff = self.eff_pool(self.eff_backbone(x)).flatten(1)
        f_mob = self.mob_pool(self.mob_backbone(x)).flatten(1)
        
        fused = torch.cat([f_r50, f_eff, f_mob], dim=1)
        embedding = self.fusion(fused)
        
        return {
            'gel_logits': self.gel_head(embedding),
            'cond_logits': self.cond_head(embedding),
            'multi_logits': self.multi_head(embedding),
            'embedding': embedding
        }


def load_model(weights_path=None, device=None, version='v1'):
    """
    Loads either Model v1 (ResNet-50) or Model v2 (Tri-Hybrid Ensemble).
    Args:
        weights_path: Optional explicit path to .pth file.
        device: Torch compute device (CUDA / CPU).
        version: 'v1' or 'v2'.
    """
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
    script_dir = os.path.dirname(os.path.abspath(__file__))
    ver_key = 'v2' if str(version).strip().lower() in ('v2', '2', 'hybrid') else 'v1'
    
    if weights_path is None:
        fname = MODEL_METADATA[ver_key]['weights_file']
        weights_path = os.path.join(script_dir, fname)
        
    if not os.path.exists(weights_path):
        raise FileNotFoundError(f"Model checkpoint for {ver_key} not found at: {weights_path}")

    if ver_key == 'v2':
        model = TriHybridSilicaClassifier(pretrained=False)
        checkpoint = torch.load(weights_path, map_location=device, weights_only=False)
        state_dict = checkpoint.get('model_state_dict', checkpoint)
        model.load_state_dict(state_dict)
        model.model_version = 'v2'
    else:
        model = build_resnet50_model()
        checkpoint = torch.load(weights_path, map_location=device, weights_only=False)
        state_dict = checkpoint.get('model_state_dict', checkpoint)
        model.load_state_dict(state_dict)
        model.model_version = 'v1'

    model.to(device)
    model.eval()
    return model, device


def forward_model_inference(model, tensor):
    """
    Uniform forward inference interface for both Model v1 and Model v2.
    Returns:
        raw_probs: numpy array of length 6 representing class probability distribution.
        extra_info: dict with multi-task decomposed probabilities (if Model v2).
    """
    version = getattr(model, 'model_version', 'v1')
    if version == 'v2':
        out = model(tensor)
        gel_probs = torch.softmax(out['gel_logits'], dim=1).cpu().numpy()[0]   # [2]: [Blue, Orange]
        cond_probs = torch.softmax(out['cond_logits'], dim=1).cpu().numpy()[0] # [3]: [Unsat, Semi, Sat]
        
        # Joint probability across the 6 condition states:
        # id 0: Blue Unsaturated (g=0, c=0)
        # id 1: Blue Semi-Saturated (g=0, c=1)
        # id 2: Blue Saturated (g=0, c=2)
        # id 3: Orange Unsaturated (g=1, c=0)
        # id 4: Orange Semi-Saturated (g=1, c=1)
        # id 5: Orange Saturated (g=1, c=2)
        raw_probs = np.zeros(6, dtype=np.float32)
        for g in range(2):
            for c in range(3):
                raw_probs[g * 3 + c] = gel_probs[g] * cond_probs[c]
                
        tot = np.sum(raw_probs)
        if tot > 0:
            raw_probs = raw_probs / tot
            
        multi_sig = torch.sigmoid(out['multi_logits']).cpu().numpy()[0]
        extra_info = {
            'gel_probabilities': {'Blue': float(gel_probs[0]), 'Orange': float(gel_probs[1])},
            'condition_probabilities': {'Unsaturated': float(cond_probs[0]), 'Semi-Saturated': float(cond_probs[1]), 'Saturated': float(cond_probs[2])},
            'multi_label_confidences': [round(float(p) * 100.0, 2) for p in multi_sig]
        }
        return raw_probs, extra_info
    else:
        logits = model(tensor)
        raw_probs = torch.softmax(logits, dim=1).cpu().numpy()[0]
        return raw_probs, None

# -------------------------------------------------------------------------
# 2. COMPUTER VISION BREATHER ROI LOCALIZATION
# -------------------------------------------------------------------------

def find_silica_gel_roi(pil_img):
    """
    Intelligent Multi-Scenario Breather & Specimen Locator:
    Accurately handles all 3 primary field image types:
    1. Studio / Catalog shots: Strips pure white background borders.
    2. Cylindrical Transformer Breather Vessels: Accurately locates closed glass
       breathers (including transition state columns where top is Blue and bottom is Pink).
    3. Macro / Close-up shots: Detects large desiccant bead clusters in dishes/trays.
    """
    img_rgb = pil_img.convert('RGB')
    img_bgr = cv2.cvtColor(np.array(img_rgb), cv2.COLOR_RGB2BGR)
    h_img, w_img, _ = img_bgr.shape
    total_area = float(h_img * w_img)
    
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    
    # 1. STUDIO / CATALOG PRODUCT SHOT: Plain White or Very Light Margin
    is_white = (img_bgr[:, :, 0] > 220) & (img_bgr[:, :, 1] > 220) & (img_bgr[:, :, 2] > 220)
    white_fraction = np.mean(is_white)
    if white_fraction > 0.35:
        fg_mask = (~is_white).astype(np.uint8) * 255
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7))
        fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_CLOSE, kernel)
        contours, _ = cv2.findContours(fg_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        valid = [c for c in contours if cv2.contourArea(c) > (total_area * 0.05)]
        if valid:
            best = max(valid, key=cv2.contourArea)
            x, y, w, h = cv2.boundingRect(best)
            pad_x = int(w * 0.04)
            pad_y = int(h * 0.04)
            x1 = max(0, x - pad_x)
            y1 = max(0, y - pad_y)
            x2 = min(w_img, x + w + pad_x)
            y2 = min(h_img, y + h + pad_y)
            if (x2 - x1) * (y2 - y1) > (total_area * 0.85):
                return pil_img, False, (0, 0, w_img, h_img), "Full Frame Studio Shot"
            return pil_img.crop((x1, y1, x2, y2)), True, (x1, y1, x2, y2), "Studio Breather Vessel Crop"

    # 2. DESICCANT CHEMICAL INDICATOR SPECTRAL MASKS
    # Orange series (Amber Orange 4-24, Olive 25-42, Dark Green 43-60)
    m_orange = cv2.inRange(hsv, np.array([4, 50, 35]), np.array([24, 255, 255]))
    m_olive  = cv2.inRange(hsv, np.array([25, 40, 35]), np.array([42, 255, 255]))
    m_darkgreen = cv2.inRange(hsv, np.array([43, 35, 30]), np.array([60, 255, 255]))
    m_orange_series = cv2.bitwise_or(m_orange, cv2.bitwise_or(m_olive, m_darkgreen))
    
    # Blue series (Royal Blue 95-135, Purple 136-155, Rose Pink 156-180 and 0-4)
    m_blue   = cv2.inRange(hsv, np.array([95, 65, 40]), np.array([135, 255, 255]))
    m_purple = cv2.inRange(hsv, np.array([136, 45, 40]), np.array([155, 255, 255]))
    m_pink   = cv2.inRange(hsv, np.array([156, 45, 40]), np.array([180, 255, 255])) | cv2.inRange(hsv, np.array([0, 45, 40]), np.array([4, 255, 255]))
    m_blue_series = cv2.bitwise_or(cv2.bitwise_or(m_blue, m_purple), m_pink)
    
    # Suppress outdoor sky or full-frame borders that touch (0, 0) and span broadly
    for m in [m_orange_series, m_blue_series]:
        n_comp, labels, stats, _ = cv2.connectedComponentsWithStats(m)
        for i in range(1, n_comp):
            c_w = stats[i, cv2.CC_STAT_WIDTH]
            c_h = stats[i, cv2.CC_STAT_HEIGHT]
            c_x = stats[i, cv2.CC_STAT_LEFT]
            c_y = stats[i, cv2.CC_STAT_TOP]
            if (c_w > w_img * 0.70 and c_h > h_img * 0.70) or (c_x == 0 and c_y == 0 and c_w > w_img * 0.35):
                m[labels == i] = 0

    # 3. WIDE-ANGLE TRANSFORMER FIELD PHOTO (0.8 <= h/w <= 3.5)
    col_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (11, 25))
    channels = [
        ('Blue Breather Vessel', m_blue_series, 1.4),
        ('Orange Breather Vessel', m_orange_series, 1.4),
        ('Pure Blue Core', m_blue, 1.0),
        ('Pure Pink Core', m_pink, 1.0),
        ('Pure Orange Core', m_orange, 1.0)
    ]
    
    candidates = []
    for cname, raw_mask, weight in channels:
        if cv2.countNonZero(raw_mask) < 80:
            continue
            
        fused = cv2.morphologyEx(raw_mask, cv2.MORPH_CLOSE, col_kernel)
        fused = cv2.morphologyEx(fused, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5)))
        
        contours, _ = cv2.findContours(fused, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < max(500, total_area * 0.008):
                continue
                
            x, y, w, h_box = cv2.boundingRect(cnt)
            aspect_ratio = float(h_box) / max(1, w)
            rect_fill = area / float(w * h_box)
            
            if (w / float(w_img) > 0.82 and h_box / float(h_img) > 0.82):
                continue
            if y == 0 and (w / float(w_img) > 0.28):
                continue
            if (w / float(w_img) < 0.03) or (h_box / float(h_img) < 0.05):
                continue
                
            roi_hsv = hsv[y:y+h_box, x:x+w]
            sat = roi_hsv[:,:,1]
            high_sat_ratio = float(np.mean(sat > 60))
            mean_sat = float(np.mean(sat))
            
            roi_gray = gray[y:y+h_box, x:x+w]
            lap_var = float(cv2.Laplacian(roi_gray, cv2.CV_64F).var()) if roi_gray.size > 0 else 0.0
            
            score = 0.0
            if 0.80 <= aspect_ratio <= 3.2:
                score += 65.0
            elif 0.65 <= aspect_ratio <= 4.0:
                score += 30.0
            else:
                score -= 35.0
                
            score += min(50.0, high_sat_ratio * 60.0) + min(20.0, (mean_sat / 255.0) * 25.0)
            if lap_var > 120:
                score += 20.0
            elif lap_var > 40:
                score += 10.0
            else:
                score -= 15.0
                
            if 0.45 <= rect_fill <= 0.95:
                score += 15.0
            score += min(40.0, np.sqrt(area) * 0.45)
            score *= weight
            
            candidates.append({
                'bbox': (x, y, w, h_box),
                'score': score,
                'cname': cname,
                'area': area
            })
            
    if candidates:
        candidates.sort(key=lambda k: k['score'], reverse=True)
        best = candidates[0]
        if best['score'] >= 50.0 and (0.005 <= (best['bbox'][2] * best['bbox'][3] / total_area) <= 0.65):
            x, y, w, h_box = best['bbox']
            pad_x = int(w * 0.10)
            pad_y = int(h_box * 0.12)
            x1 = max(0, x - pad_x)
            y1 = max(0, y - pad_y)
            x2 = min(w_img, x + w + pad_x)
            y2 = min(h_img, y + h_box + pad_y)
            crop = pil_img.crop((x1, y1, x2, y2))
            return crop, True, (x1, y1, x2, y2), f"Transformer Breather Vessel ({best['cname']})"

    # 4. MACRO / CLOSE-UP CHECK: Large desiccant bead clusters
    for s_name, s_mask in [('Orange', m_orange_series), ('Blue', m_blue_series)]:
        if cv2.countNonZero(s_mask) > (total_area * 0.25):
            k_beads = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15))
            closed_beads = cv2.morphologyEx(s_mask, cv2.MORPH_CLOSE, k_beads)
            n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(closed_beads)
            for i in range(1, n_labels):
                c_area = stats[i, cv2.CC_STAT_AREA]
                c_x = stats[i, cv2.CC_STAT_LEFT]
                c_y = stats[i, cv2.CC_STAT_TOP]
                c_w = stats[i, cv2.CC_STAT_WIDTH]
                c_h = stats[i, cv2.CC_STAT_HEIGHT]
                
                if s_name == 'Blue' and c_y == 0 and (c_w / float(w_img) > 0.40):
                    continue
                    
                if (c_area > (total_area * 0.25)) and (c_w / float(w_img) > 0.40) and (c_h / float(h_img) > 0.40):
                    pad = int(min(w_img, h_img) * 0.03)
                    x1 = max(0, int(c_x - pad))
                    y1 = max(0, int(c_y - pad))
                    x2 = min(w_img, int(c_x + c_w + pad))
                    y2 = min(h_img, int(c_y + c_h + pad))
                    if (x2 - x1) * (y2 - y1) > (total_area * 0.70):
                        return pil_img, False, (0, 0, w_img, h_img), f"Full Frame {s_name} Silica Balls (Close-Up)"
                    return pil_img.crop((x1, y1, x2, y2)), True, (x1, y1, x2, y2), f"Close-up {s_name} Bead Cluster"

    return pil_img, False, (0, 0, w_img, h_img), "Full Frame Image"


def analyze_image_color(pil_img):
    """
    Measures the actual chemical color of silica gel desiccant beads inside the glass container,
    excluding metal flanges, shadows, and specular glass glare.
    """
    arr = np.array(pil_img.convert('RGB'))
    r, g, b = arr[:,:,0].astype(float), arr[:,:,1].astype(float), arr[:,:,2].astype(float)
    mx = np.maximum(np.maximum(r, g), b)
    mn = np.minimum(np.minimum(r, g), b)
    df = mx - mn
    
    # Saturation
    s = np.zeros_like(mx)
    nonzero = mx > 10.0
    s[nonzero] = df[nonzero] / mx[nonzero]
    
    # Exclude near-white specular highlights (R>225, G>225, B>225), deep shadows (mx<25), and neutral gray metal (s<0.14)
    is_glare = (r > 225) & (g > 225) & (b > 225)
    is_shadow = mx < 25.0
    is_gray_metal = s < 0.14
    
    bead_mask = ~(is_glare | is_shadow | is_gray_metal)
    
    if np.sum(bead_mask) > 40:
        pixels = arr[bead_mask]
        mean_rgb = pixels.mean(axis=0).astype(int)
    else:
        non_bg = ~(is_glare | is_shadow)
        if np.sum(non_bg) > 40:
            mean_rgb = arr[non_bg].mean(axis=0).astype(int)
        else:
            mean_rgb = arr.mean(axis=(0, 1)).astype(int)
            
    r_norm = float(mean_rgb[0]) / 255.0
    g_norm = float(mean_rgb[1]) / 255.0
    b_norm = float(mean_rgb[2]) / 255.0
    h_val, s_val, v_val = colorsys.rgb_to_hsv(r_norm, g_norm, b_norm)
    
    return {
        'mean_rgb': tuple(int(x) for x in mean_rgb),
        'hex': f'#{mean_rgb[0]:02x}{mean_rgb[1]:02x}{mean_rgb[2]:02x}',
        'h_deg': round(float(h_val * 360.0), 1),
        's_pct': round(float(s_val * 100.0), 1),
        'v_pct': round(float(v_val * 100.0), 1)
    }


def apply_chemical_physics_gating(raw_probs, h_deg, s_pct):
    """
    Chemical Physics Gating:
    Silica gel color transitions are mathematically governed by indicator wavelengths.
    Orange / Amber / Olive / Dark Green Series:
      - Amber Orange (Unsaturated): Hue 5° - 55°
      - Olive / Yellow-Green (Semi-Saturated): Hue 55° - 95°
      - Dark Green / Teal (Saturated): Hue 95° - 165°
    Blue / Purple / Pink Series:
      - Deep Royal Blue (Unsaturated): Hue 185° - 265°
      - Purple / Violet (Semi-Saturated): Hue 265° - 325°
      - Rose Pink (Saturated): Hue > 325° or Hue < 5°
    """
    calibrated = np.copy(raw_probs)
    
    # 1. Orange / Amber / Red-Orange indicator (5° to 55°)
    if 5 <= h_deg <= 55 and s_pct >= 12:
        calibrated[3] *= 5.5  # orange_unsaturated
        calibrated[4] *= 1.5  # orange_semi
        calibrated[5] *= 0.5  # orange_sat
        calibrated[:3] *= 0.01 # suppress blue series
        
    # 2. Olive / Yellow-Green (55° to 95°)
    elif 55 < h_deg <= 95 and s_pct >= 10:
        calibrated[4] *= 4.0  # orange_semi
        calibrated[5] *= 1.5  # orange_sat
        calibrated[:3] *= 0.05
        
    # 3. Dark Green / Teal (95° to 165°)
    elif 95 < h_deg <= 165 and s_pct >= 8:
        calibrated[5] *= 4.5  # orange_sat
        calibrated[4] *= 1.5  # orange_semi
        calibrated[:3] *= 0.02
        
    # 4. Royal / Cobalt Blue (185° to 265°)
    elif 185 <= h_deg <= 265 and s_pct >= 12:
        calibrated[0] *= 4.5  # blue_unsaturated
        calibrated[1] *= 1.5  # blue_semi
        calibrated[2] *= 0.5  # blue_sat
        calibrated[3:] *= 0.02 # suppress orange series
        
    # 5. Purple / Violet (265° to 325°)
    elif 265 < h_deg <= 325 and s_pct >= 10:
        calibrated[1] *= 4.5  # blue_semi
        calibrated[0] *= 1.2
        calibrated[3:] *= 0.05

    # 6. Pink / Rose (Saturated Blue Silica Gel: Hue > 325° or Hue < 5°)
    elif (h_deg > 325 or h_deg < 5) and s_pct >= 8:
        calibrated[2] *= 5.0  # blue_saturated
        calibrated[1] *= 1.5  # blue_semi
        calibrated[3:] *= 0.02 # suppress orange series

    # Renormalize
    total = np.sum(calibrated)
    if total > 0:
        calibrated = calibrated / total
    return calibrated

# -------------------------------------------------------------------------
# 3. COMPLETE PIPELINE PREDICTION
# -------------------------------------------------------------------------

def predict_silica_gel(image_path_or_pil, model=None, device=None, show_plot=False, save_plot_path=None, crop_bbox=None, model_version='v1'):
    ver_key = 'v2' if str(model_version).strip().lower() in ('v2', '2', 'hybrid') else 'v1'
    if model is None:
        model, device = load_model(device=device, version=ver_key)
    if device is None:
        device = next(model.parameters()).device

    active_version = getattr(model, 'model_version', ver_key)

    if isinstance(image_path_or_pil, str):
        if not os.path.exists(image_path_or_pil):
            raise FileNotFoundError(f"File not found: {image_path_or_pil}")
        pil_img = Image.open(image_path_or_pil).convert('RGB')
    elif isinstance(image_path_or_pil, Image.Image):
        pil_img = image_path_or_pil.convert('RGB')
    else:
        raise ValueError("Input must be a file path string or PIL.Image instance")

    w_img, h_img = pil_img.size

    # 1. Closed Glass Breather Container Localization & Cropping
    if crop_bbox is not None and len(crop_bbox) == 4:
        x1, y1, x2, y2 = [int(v) for v in crop_bbox]
        x1 = max(0, min(w_img - 2, x1))
        y1 = max(0, min(h_img - 2, y1))
        x2 = max(x1 + 4, min(w_img, x2))
        y2 = max(y1 + 4, min(h_img, y2))
        roi_img = pil_img.crop((x1, y1, x2, y2))
        roi_found = True
        bbox = (x1, y1, x2, y2)
        detection_type = "User Custom Crop"
    else:
        roi_img, roi_found, bbox, detection_type = find_silica_gel_roi(pil_img)

    color_info = analyze_image_color(roi_img)

    # Encode cropped glass container to base64 for UI & inspection
    buf = io.BytesIO()
    roi_img.save(buf, format="JPEG", quality=92)
    cropped_b64 = base64.b64encode(buf.getvalue()).decode('utf-8')

    # 2. Neural Inference (Model v1 or Model v2) on the Cropped Glass Container
    tensor = infer_transforms(roi_img).unsqueeze(0).to(device)
    with torch.no_grad():
        raw_probs, multi_task_meta = forward_model_inference(model, tensor)

    # 3. Chemical Physics-Prior Calibration
    probs = apply_chemical_physics_gating(raw_probs, color_info['h_deg'], color_info['s_pct'])
    pred_idx = int(np.argmax(probs))
    confidence = float(probs[pred_idx] * 100.0)

    pred_info = CLASS_DEFS[pred_idx]
    is_valid_gel = color_info['s_pct'] >= 8.0 or confidence >= 45.0

    result = {
        'model_version': active_version,
        'model_metadata': MODEL_METADATA.get(active_version, MODEL_METADATA['v1']),
        'is_valid_gel': is_valid_gel,
        'gel_type': pred_info['gel'] if is_valid_gel else 'No Gel Detected',
        'condition': pred_info['condition'] if is_valid_gel else 'Background / Clutter',
        'class_name': pred_info['name'] if is_valid_gel else 'background_clutter',
        'confidence_pct': round(confidence, 2),
        'characteristic_color': pred_info['color'],
        'dominant_color': color_info,
        'roi_bbox': list(bbox),
        'roi_found': roi_found,
        'detection_type': detection_type,
        'cropped_container_b64': cropped_b64,
        'image_dimensions': [w_img, h_img],
        'raw_probabilities': {c['name']: round(float(p) * 100.0, 2) for c, p in zip(CLASS_DEFS, raw_probs)},
        'all_probabilities': {c['name']: round(float(p) * 100.0, 2) for c, p in zip(CLASS_DEFS, probs)},
        'multi_task_meta': multi_task_meta
    }

    if show_plot or save_plot_path:
        fig = plt.figure(figsize=(13, 4))
        
        ax1 = fig.add_subplot(1, 3, 1)
        ax1.imshow(roi_img)
        ax1.set_title(f"ROI ({MODEL_METADATA[active_version]['short_name']})", fontsize=11, fontweight='bold')
        ax1.axis('off')

        ax2 = fig.add_subplot(1, 3, 2)
        swatch = np.full((100, 100, 3), color_info['mean_rgb'], dtype=np.uint8)
        ax2.imshow(swatch)
        ax2.set_title("Dominant Chemical Color", fontsize=11, fontweight='bold')
        ax2.axis('off')
        text_desc = (
            f"Hex: {color_info['hex']}\n"
            f"RGB: {color_info['mean_rgb']}\n"
            f"Hue: {color_info['h_deg']}°\n"
            f"Saturation: {color_info['s_pct']}%\n"
            f"Brightness: {color_info['v_pct']}%"
        )
        ax2.text(50, 125, text_desc, ha='center', fontsize=10, family='monospace',
                 bbox=dict(boxstyle="round,pad=0.5", facecolor="#f0f0f0", edgecolor="#ccc"))
        ax2.set_ylim(155, -10)

        ax3 = fig.add_subplot(1, 3, 3)
        bar_colors = ['#1f77b4' if 'blue' in name else '#ff7f0e' for name in CLASS_NAMES]
        y_pos = np.arange(len(CLASS_NAMES))
        bars = ax3.barh(y_pos, probs * 100.0, color=bar_colors, edgecolor='black', alpha=0.85)
        ax3.set_yticks(y_pos)
        ax3.set_yticklabels(CLASS_DISPLAY, fontsize=8)
        ax3.invert_yaxis()
        ax3.set_xlabel('Probability (%)')
        ax3.set_xlim(0, 100)
        ax3.grid(axis='x', linestyle=':', alpha=0.5)
        if is_valid_gel:
            bars[pred_idx].set_edgecolor('red')
            bars[pred_idx].set_linewidth(2)
        ax3.set_title(f"{MODEL_METADATA[active_version]['short_name']}: {pred_info['gel']} - {pred_info['condition']}\nConfidence: {confidence:.1f}%",
                      fontsize=10, fontweight='bold')

        plt.tight_layout()
        if save_plot_path:
            plt.savefig(save_plot_path, dpi=200, bbox_inches='tight')
            print(f"Plot saved to: {save_plot_path}")
        if show_plot:
            plt.show()
        plt.close()

    return result


def analyze_breather_zones(image_path_or_pil, model=None, device=None, crop_bbox=None, model_version='v1'):
    """
    Vertical Zonal Slicing & Dual-Condition Detection:
    Slices the localized breather column into Top, Middle, Bottom zones.
    """
    ver_key = 'v2' if str(model_version).strip().lower() in ('v2', '2', 'hybrid') else 'v1'
    if model is None:
        model, device = load_model(device=device, version=ver_key)
    if device is None:
        device = next(model.parameters()).device

    if isinstance(image_path_or_pil, str):
        if not os.path.exists(image_path_or_pil):
            raise FileNotFoundError(f"File not found: {image_path_or_pil}")
        pil_img = Image.open(image_path_or_pil).convert('RGB')
    elif isinstance(image_path_or_pil, Image.Image):
        pil_img = image_path_or_pil.convert('RGB')
    else:
        raise ValueError("Input must be a file path string or PIL.Image instance")

    if crop_bbox is not None and len(crop_bbox) == 4:
        w_img, h_img = pil_img.size
        x1, y1, x2, y2 = [int(v) for v in crop_bbox]
        x1 = max(0, min(w_img - 2, x1))
        y1 = max(0, min(h_img - 2, y1))
        x2 = max(x1 + 4, min(w_img, x2))
        y2 = max(y1 + 4, min(h_img, y2))
        roi_img = pil_img.crop((x1, y1, x2, y2))
    else:
        roi_img, _, _, _ = find_silica_gel_roi(pil_img)
    w, h = roi_img.size
    
    zone_coords = [
        ('Top Zone (Inlet Front)',   (0, 0, w, int(h * 0.45))),
        ('Middle Zone (Transition)', (0, int(h * 0.28), w, int(h * 0.72))),
        ('Bottom Zone (Inlet Port)', (0, int(h * 0.55), w, h))
    ]
    
    zone_results = []
    with torch.no_grad():
        for zone_name, box in zone_coords:
            crop = roi_img.crop(box)
            color_data = analyze_image_color(crop)
            tensor = infer_transforms(crop).unsqueeze(0).to(device)
            raw_p, _ = forward_model_inference(model, tensor)
            
            p = apply_chemical_physics_gating(raw_p, color_data['h_deg'], color_data['s_pct'])
            idx = int(np.argmax(p))
            conf = float(p[idx] * 100.0)
            valid = color_data['s_pct'] >= 8.0 or conf >= 45.0
            
            cdef = CLASS_DEFS[idx]
            cond_id = idx % 3
            
            zone_results.append({
                'zone_name': zone_name,
                'is_valid_gel': valid,
                'gel_type': cdef['gel'] if valid else 'No Gel',
                'condition': cdef['condition'] if valid else 'Background',
                'cond_id': cond_id if valid else -1,
                'confidence': round(conf, 1),
                'dominant_color': color_data
            })

    valid_zones = [z for z in zone_results if z['is_valid_gel']]
    if not valid_zones:
        return {
            'zones': zone_results,
            'verdict': {
                'status': 'REJECTED_AS_BACKGROUND',
                'saturation_pct': 0.0,
                'multi_condition_flag': False,
                'message': 'No valid silica gel detected. Image is background clutter or reflection.'
            }
        }

    cond_weights = {0: 0.0, 1: 50.0, 2: 100.0}
    sat_pct = np.mean([cond_weights[z['cond_id']] for z in valid_zones])
    conditions_present = set(z['cond_id'] for z in valid_zones)
    multi_flag = len(conditions_present) > 1

    return {
        'zones': zone_results,
        'verdict': {
            'status': 'HEALTHY_ACTIVE' if sat_pct <= 25.0 else ('PARTIAL_SATURATION' if sat_pct <= 65.0 else 'CRITICAL_EXHAUSTED'),
            'saturation_pct': round(float(sat_pct), 1),
            'multi_condition_flag': multi_flag,
            'message': f"Breather is {sat_pct:.1f}% saturated. {'Multi-condition gradient detected between top and bottom!' if multi_flag else 'Uniform saturation throughout.'}"
        }
    }


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Classify Silica Gel Condition (Unsaturated, Semi-Saturated, Saturated)")
    parser.add_argument('--image', type=str, required=True, help="Path to input image file")
    parser.add_argument('--model-version', type=str, default='v1', choices=['v1', 'v2'], help="Select Model Version: v1 (ResNet-50) or v2 (Tri-Hybrid)")
    parser.add_argument('--weights', type=str, default=None, help="Path to model weights file (.pth)")
    parser.add_argument('--save-plot', type=str, default=None, help="Path to save result visualization figure (.png)")
    parser.add_argument('--no-plot', action='store_true', help="Do not display interactive plot")

    args = parser.parse_args()

    model, device = load_model(weights_path=args.weights, version=args.model_version)
    active_meta = MODEL_METADATA[model.model_version]
    print(f"Loaded {active_meta['name']} on device: {device}")
    print(f"Architecture: {active_meta['architecture']}")
    print(f"Footprint   : {active_meta['parameters']} ({active_meta['model_size']})")

    res = predict_silica_gel(
        args.image,
        model=model,
        device=device,
        show_plot=not args.no_plot,
        save_plot_path=args.save_plot,
        model_version=args.model_version
    )

    print("=" * 65)
    print(f"SILICA GEL CLASSIFICATION RESULT ({active_meta['short_name']})")
    print("=" * 65)
    print(f"Image File    : {args.image}")
    print(f"Model Version : {res['model_version'].upper()} ({active_meta['badge']})")
    print(f"Gel Type      : {res['gel_type']} Silica Gel")
    print(f"Condition     : {res['condition']}")
    print(f"Valid Gel     : {res['is_valid_gel']}")
    print(f"Confidence    : {res['confidence_pct']}%")
    print(f"Expected Hue  : {res['characteristic_color']}")
    print(f"Measured Color: RGB={res['dominant_color']['mean_rgb']}, Hex={res['dominant_color']['hex']}, Hue={res['dominant_color']['h_deg']}°")
    print("-" * 65)
    print("Class Probabilities:")
    for c_name, prob in res['all_probabilities'].items():
        print(f"  • {c_name:<24}: {prob:5.1f}%")
    if res.get('multi_task_meta'):
        print("-" * 65)
        print("Model v2 Multi-Task Disentanglement:")
        print(f"  • Gel Logits Softmax  : {res['multi_task_meta']['gel_probabilities']}")
        print(f"  • Cond Logits Softmax : {res['multi_task_meta']['condition_probabilities']}")
    print("=" * 65)

    zonal = analyze_breather_zones(args.image, model=model, device=device, model_version=args.model_version)
    print("\nVERTICAL ZONAL BREATHER ANALYSIS")
    print("=" * 65)
    print(f"Status        : {zonal['verdict']['status']}")
    print(f"Saturation %  : {zonal['verdict']['saturation_pct']}%")
    print(f"Multi-Gradient: {zonal['verdict']['multi_condition_flag']}")
    print(f"Summary       : {zonal['verdict']['message']}")
    print("-" * 65)
    for z in zonal['zones']:
        print(f"  • {z['zone_name']:<28}: {z['gel_type']} | {z['condition']} ({z['confidence']}%)")
    print("=" * 65)
