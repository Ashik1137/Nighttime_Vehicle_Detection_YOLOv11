import os
import cv2
import torch
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt

from ultralytics import YOLO
from sklearn.manifold import TSNE

# -----------------------------
# Configuration & Paths
# -----------------------------
CLEAR_PATH = r"C:\Users\LEGION\traffic_detection\dataset\images\test_day"
FOGGY_PATH = r"C:\Users\LEGION\traffic_detection\dataset\images\test_night"
MODEL_PATH = r"C:\Users\LEGION\traffic_detection\runs\detect\finalmodel0.5\weights\best.pt"
# MODEL_PATH = r"C:\Users\LEGION\traffic_detection\runs\detect\newbaseline\weights\best.pt"

# Choose the feature type for t-SNE:
# - "backbone": ROI-pooled backbone features for a fair same-layer baseline/final comparison
# - "projection": contrastive projection head output, which is the exact embedding optimized by NT-Xent
FEATURE_TYPE = "backbone"

# Set TARGET_CLASS_ID to the object you want to analyze.
# This should match the class IDs used in your dataset labels.
TARGET_CLASS_ID = 0
CLASS_NAME = "Car"
IMG_SIZE = 640
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# -----------------------------
# Model Setup
# -----------------------------
model = YOLO(MODEL_PATH)
model.to(DEVICE)
model.model.eval()

print(f"Loaded model: {MODEL_PATH}")
print(f"Feature type: {FEATURE_TYPE}")

# -----------------------------
# Image / Box Preprocessing
# -----------------------------
def _to_model_input(image_bgr):
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    image_rgb = cv2.resize(image_rgb, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_LINEAR)
    image_tensor = torch.from_numpy(image_rgb).permute(2, 0, 1).float() / 255.0
    return image_tensor.unsqueeze(0).to(DEVICE)


def _load_gt_boxes(image_path, target_cls):
    label_path = os.path.join(
        os.path.dirname(image_path).replace("images", "labels"),
        os.path.splitext(os.path.basename(image_path))[0] + ".txt",
    )
    if not os.path.exists(label_path):
        return []

    boxes = []
    with open(label_path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if not parts:
                continue
            cls_id = int(float(parts[0]))
            if cls_id != target_cls:
                continue
            cx, cy, w, h = map(float, parts[1:5])
            boxes.append([cx, cy, w, h])
    return boxes


def _extract_roi_backbone_features(model_module, x, bboxes, batch_idx):
    """Mirror the same ROI pooling that the contrastive loss uses, but without the projection head."""
    feat_map = model_module._extract_backbone_feature(x)
    device = feat_map.device
    bboxes = bboxes.to(device=device)
    batch_idx = batch_idx.to(device=device, dtype=torch.long)

    feat_h, feat_w = feat_map.shape[-2:]
    roi_features = []

    for img_idx in range(x.shape[0]):
        obj_mask = batch_idx == img_idx
        if not obj_mask.any():
            continue

        boxes = bboxes[obj_mask]
        feat_i = feat_map[img_idx : img_idx + 1]
        for box in boxes:
            x_center, y_center, box_w, box_h = [float(v) for v in box.tolist()]
            x1 = int(round(max(0.0, (x_center - box_w / 2.0) * feat_w)))
            y1 = int(round(max(0.0, (y_center - box_h / 2.0) * feat_h)))
            x2 = int(round(min(float(feat_w), (x_center + box_w / 2.0) * feat_w)))
            y2 = int(round(min(float(feat_h), (y_center + box_h / 2.0) * feat_h)))

            if x2 <= x1 or y2 <= y1:
                roi = torch.zeros((1, feat_i.shape[1], 1, 1), device=device, dtype=feat_i.dtype)
            else:
                roi = feat_i[:, :, y1:y2, x1:x2]
                if roi.numel() == 0:
                    roi = torch.zeros((1, feat_i.shape[1], 1, 1), device=device, dtype=feat_i.dtype)
                else:
                    roi = F.adaptive_avg_pool2d(roi, (1, 1))

            roi_features.append(roi)

    if not roi_features:
        return None

    embeddings = torch.cat(roi_features, dim=0)
    return embeddings.flatten(1)


def _extract_projection_features(model_module, x, bboxes, batch_idx):
    """Extract the exact contrastive embedding used by the loss if a projection head is available."""
    if not hasattr(model_module, "init_contrastive_modules"):
        return None

    model_module.init_contrastive_modules()
    if not hasattr(model_module, "projection_head") or model_module.projection_head is None:
        return None

    return model_module._extract_object_level_embeddings(x, bboxes, batch_idx)


# -----------------------------
# Feature Extraction Function
# -----------------------------
def extract_filtered_features(image_path, target_cls):
    img = cv2.imread(image_path)
    if img is None:
        return []

    boxes = _load_gt_boxes(image_path, target_cls)
    if not boxes:
        return []

    image_tensor = _to_model_input(img)
    bboxes = torch.tensor(boxes, dtype=torch.float32, device=DEVICE)
    batch_idx = torch.zeros(bboxes.shape[0], dtype=torch.long, device=DEVICE)

    with torch.no_grad():
        if FEATURE_TYPE == "projection":
            feat = _extract_projection_features(model.model, image_tensor, bboxes, batch_idx)
            if feat is None:
                # fallback to backbone ROI features if no projection head exists in this checkpoint
                feat = _extract_roi_backbone_features(model.model, image_tensor, bboxes, batch_idx)
        else:
            feat = _extract_roi_backbone_features(model.model, image_tensor, bboxes, batch_idx)

        if feat is None:
            return []

        return [feat[i].cpu().numpy() for i in range(feat.shape[0])]


# -----------------------------
# Data Collection
# -----------------------------
print(f"Extracting features for class ID: {TARGET_CLASS_ID}...")

clear_features = []
foggy_features = []

for img_name in os.listdir(CLEAR_PATH):
    if img_name.lower().endswith((".png", ".jpg", ".jpeg")):
        path = os.path.join(CLEAR_PATH, img_name)
        feats = extract_filtered_features(path, TARGET_CLASS_ID)
        clear_features.extend(feats)

for img_name in os.listdir(FOGGY_PATH):
    if img_name.lower().endswith((".png", ".jpg", ".jpeg")):
        path = os.path.join(FOGGY_PATH, img_name)
        feats = extract_filtered_features(path, TARGET_CLASS_ID)
        foggy_features.extend(feats)

# -----------------------------
# t-SNE & Visualization
# -----------------------------
if len(clear_features) > 0 and len(foggy_features) > 0:
    X = np.vstack(clear_features + foggy_features)
    labels = np.array([0] * len(clear_features) + [1] * len(foggy_features))

    print(f"Running t-SNE on {len(X)} samples...")
    tsne = TSNE(n_components=2, random_state=42, perplexity=min(30, max(2, len(X) // 5)), init="pca")
    X_tsne = tsne.fit_transform(X)

    plt.figure(figsize=(10, 7))
    plt.scatter(X_tsne[labels == 0, 0], X_tsne[labels == 0, 1], c="red", label="Clear", alpha=0.6, edgecolors="w")
    plt.scatter(X_tsne[labels == 1, 0], X_tsne[labels == 1, 1], c="blue", label="Night", alpha=0.6, edgecolors="w")

    plt.legend()
    plt.title(f"t-SNE Object-Level Embedding: {CLASS_NAME}")
    plt.xlabel("t-SNE Dimension 1")
    plt.ylabel("t-SNE Dimension 2")
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.show()
else:
    print("Error: Not enough objects detected in one or both domains to plot.")