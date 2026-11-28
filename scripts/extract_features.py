import os
import cv2
import torch
import numpy as np
from ultralytics import YOLO

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Load model
model = YOLO(r"C:\Users\LEGION\traffic_detection\runs\detect\newfinalmodel0.5\weights\best.pt")
net = model.model.to(device)
net.eval()

# Hook to save backbone features
feature_maps = []

def hook_fn(module, input, output):
    feature_maps.append(output)

hook = net.model[9].register_forward_hook(hook_fn)

features = []
labels = []

folders = [
    (r"tsne_dataset\day", 0),
    (r"tsne_dataset\night", 1)
]

for folder, label in folders:

    for file in sorted(os.listdir(folder)):

        path = os.path.join(folder, file)

        img = cv2.imread(path)

        if img is None:
            continue

        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (640, 640))
        img = img.astype(np.float32) / 255.0

        img = torch.from_numpy(img).permute(2, 0, 1).unsqueeze(0).to(device)

        feature_maps.clear()

        with torch.no_grad():
            net(img)

        feat = feature_maps[0]
        feat = torch.nn.functional.adaptive_avg_pool2d(feat, (1, 1))
        feat = feat.squeeze().cpu().numpy()

        features.append(feat)
        labels.append(label)

hook.remove()

features = np.array(features)
labels = np.array(labels)

np.save("features.npy", features)
np.save("labels.npy", labels)

print("Done!")
print("Features:", features.shape)
print("Labels:", labels.shape)