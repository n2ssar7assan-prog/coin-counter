from pathlib import Path
import cv2
import numpy as np

root = Path.cwd()
name = "IMG_0010.jpg"

paths = [
    root / "data" / "preprocessed" / "real_coin_dataset" / "train" / "smoothed" / name
    root / "results" / "real_dataset" / "edge_detection" / "sobel_binary" / name,
    root / "results" / "real_dataset" / "edge_detection" / "prewitt_binary" / name,
    root / "results" / "real_dataset" / "edge_detection" / "canny_binary" / name,
]

labels = ["Original", "Sobel", "Prewitt", "Canny"]
panels = []

for path, label in zip(paths, labels):
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)

    if img is None:
        raise FileNotFoundError(f"Cannot read: {path}")

    img = cv2.resize(img, (500, 500))
    img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)

    cv2.putText(
        img, label, (15, 35),
        cv2.FONT_HERSHEY_SIMPLEX, 1,
        (0, 0, 255), 2
    )
    panels.append(img)

comparison = np.hstack(panels)

output = root / "results" / "real_dataset" / "edge_detection" / "comparison_IMG_0010.jpg"
cv2.imwrite(str(output), comparison)

print(f"Comparison saved: {output}")

