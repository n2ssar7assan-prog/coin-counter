from pathlib import Path
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "results" / "real_dataset" / "edge_detection" / "selected_samples"
ORIGINAL = ROOT / "data" / "preprocessed" / "real_coin_dataset" / "train" / "smoothed"

files = [
    "IMG_0011.jpg",
    "IMG_0014.jpg",
    "IMG_0015.jpg",
    "IMG_0018.jpg",
    "IMG_0021.jpg",
]

labels = ["Smoothed", "Sobel", "Prewitt", "Canny"]
rows = []

for filename in files:
    paths = [
        ORIGINAL / filename,
        BASE / "sobel" / filename,
        BASE / "prewitt" / filename,
        BASE / "canny" / filename,
    ]

    panels = []

    for path, label in zip(paths, labels):
        img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)

        if img is None:
            raise FileNotFoundError(str(path))

        h, w = img.shape
        scale = min(260 / w, 230 / h)
        img = cv2.resize(img, (int(w * scale), int(h * scale)))

        tile = np.zeros((280, 300, 3), dtype=np.uint8)
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)

        x = (300 - img.shape[1]) // 2
        y = (230 - img.shape[0]) // 2
        tile[y:y+img.shape[0], x:x+img.shape[1]] = img

        cv2.putText(tile, label, (8, 260),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65,
                    (0, 255, 0), 2)

        panels.append(tile)

    row = np.hstack(panels)
    rows.append(row)

sheet = np.vstack(rows)

output = BASE / "all_comparisons.jpg"
cv2.imwrite(str(output), sheet)

print(f"Saved: {output}")
