import gc
import json
from pathlib import Path

import cv2
import numpy as np
import torch
import segmentation_models_pytorch as smp
import albumentations as A
from albumentations.pytorch import ToTensorV2


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "models"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

CLASS_NAMES = ["defect_a", "defect_b", "defect_c", "defect_d"]
IMG_H, IMG_W = 128, 800
TOPK = 250

with open(BASE_DIR / "config.json", "r") as f:
    WIN_CFG = json.load(f)

# Exact validation preprocessing from the notebook
val_tf = A.Compose([
    A.Normalize(
        mean=(0.485, 0.456, 0.406),
        std=(0.229, 0.224, 0.225)
    ),
    ToTensorV2(),
])


# --------------------------------------------------
# MODEL LOADING
# --------------------------------------------------


import requests
import os

RELEASE_URL = (
    "https://github.com/JEBAKUMAR2006/"
    "dl_model_deployment/releases/download/v1.0/"
)

def download_checkpoint(filename):
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    path = MODEL_DIR / filename

    if path.exists() and path.stat().st_size > 100_000_000:
        print(f"Checkpoint already downloaded: {filename}")
        return path

    url = RELEASE_URL + filename

    print(f"Downloading {filename}...")

    response = requests.get(
        url,
        stream=True,
        timeout=(30, 600)
    )
    response.raise_for_status()

    temp_path = path.with_suffix(".download")

    with open(temp_path, "wb") as f:
        for chunk in response.iter_content(chunk_size=8 * 1024 * 1024):
            if chunk:
                f.write(chunk)

    temp_path.replace(path)

    print(f"Downloaded: {filename}")
    return path


def load_checkpoint(model, filename):
    path = download_checkpoint(filename)

    state = torch.load(
        path,
        map_location="cpu",
        weights_only=True
    )

    model.load_state_dict(state, strict=True)
    del state

    model.to(DEVICE)
    model.eval()

    return model


def load_models():
    print("Loading ConvNeXt Stage 2...")

    convnext_stage2 = smp.Unet(
        encoder_name="tu-convnext_base",
        encoder_weights=None,
        in_channels=3,
        classes=4,
        decoder_channels=(256, 128, 64, 32, 16)
    )

    convnext_stage2 = load_checkpoint(
        convnext_stage2,
        "convnext_base_stage2_best.pth"
    )

    print("Loading MiT-B4 Stage 2...")

    mit_stage2 = smp.Unet(
        encoder_name="mit_b4",
        encoder_weights=None,
        in_channels=3,
        classes=4,
        decoder_channels=(256, 128, 64, 32, 16)
    )

    mit_stage2 = load_checkpoint(
        mit_stage2,
        "mit_b4_stage2_best.pth"
    )

    print("Loading MiT-B4 Stage 1...")

    mit_stage1 = smp.Unet(
        encoder_name="mit_b4",
        encoder_weights=None,
        in_channels=3,
        classes=4,
        decoder_channels=(256, 128, 64, 32, 16)
    )

    mit_stage1 = load_checkpoint(
        mit_stage1,
        "partner_model_best.pth"
    )

    print("All three models loaded successfully!")

    return convnext_stage2, mit_stage2, mit_stage1


# --------------------------------------------------
# TEST-TIME AUGMENTATION
# --------------------------------------------------

@torch.no_grad()
def predict_tta4(model, x):

    with torch.amp.autocast(
        "cuda",
        dtype=torch.float16,
        enabled=(DEVICE.type == "cuda")
    ):
        p0 = torch.sigmoid(model(x).float())

        p1 = torch.flip(
            torch.sigmoid(model(torch.flip(x, [3])).float()),
            [3]
        )

        p2 = torch.flip(
            torch.sigmoid(model(torch.flip(x, [2])).float()),
            [2]
        )

        p3 = torch.flip(
            torch.sigmoid(model(torch.flip(x, [2, 3])).float()),
            [2, 3]
        )

    return (p0 + p1 + p2 + p3) / 4.0


# --------------------------------------------------
# ENSEMBLE PREDICTION
# --------------------------------------------------

@torch.no_grad()
def predict_ensemble(models, image):

    # image must be RGB, shape 128 x 800 x 3
    if image.shape[:2] != (IMG_H, IMG_W):
        image = cv2.resize(
            image, (IMG_W, IMG_H),
            interpolation=cv2.INTER_LINEAR
        )

    tensor = val_tf(image=image)["image"]
    x = tensor.unsqueeze(0).to(DEVICE)

    convnext_stage2, mit_stage2, mit_stage1 = models

    p_ens = (
        0.60 * predict_tta4(convnext_stage2, x)
        + 0.28 * predict_tta4(mit_stage2, x)
        + 0.12 * predict_tta4(mit_stage1, x)
    )

    return p_ens[0].float().cpu().numpy()


# --------------------------------------------------
# POST-PROCESSING
# --------------------------------------------------

def apply_post(prob_map, thr, min_blob, min_total_area,
               topk_conf, topk=TOPK):

    flat = prob_map.ravel()

    if np.partition(flat, -topk)[-topk:].mean() < topk_conf:
        return np.zeros_like(prob_map, dtype=np.uint8)

    binary = (prob_map > thr).astype(np.uint8)

    if binary.sum() < min_total_area:
        return np.zeros_like(prob_map, dtype=np.uint8)

    n_lbl, labels, stats, _ = cv2.connectedComponentsWithStats(
        binary, connectivity=8
    )

    keep = np.zeros(n_lbl, dtype=np.uint8)
    keep[1:] = (
        stats[1:, cv2.CC_STAT_AREA] >= min_blob
    )

    cleaned = keep[labels]

    if cleaned.sum() < min_total_area:
        return np.zeros_like(prob_map, dtype=np.uint8)

    return cleaned


# --------------------------------------------------
# COMPLETE IMAGE PREDICTION
# --------------------------------------------------

def predict_image(models, image):

    probabilities = predict_ensemble(models, image)

    masks = {}

    for i, class_name in enumerate(CLASS_NAMES):

        cfg = WIN_CFG[class_name]

        mask = apply_post(
            probabilities[i],
            cfg["thr"],
            cfg["min_blob"],
            cfg["min_total_area"],
            cfg["topk_conf"]
        )

        masks[class_name] = mask

    return probabilities, masks
