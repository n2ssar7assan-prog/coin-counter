from pathlib import Path
import cv2
import numpy as np

root = Path.cwd()
source = root / "real_coin_dataset" / "data" / "train"
output = root / "results" / "real_dataset" / "edge_detection" / "dataset_samples.jpg"

files = sorted(source.glob("*.jpg"))[:12]
tiles = []

for path in files:
    img = cv2.imread(str(path))
    if img is None:
        continue

    h, w = img.shape[:2]
    scale = min(280 / w, 240 / h)
    img = cv2.resize(img, (int(w * scale), int(h * scale)))

    tile = np.zeros((280, 300, 3), dtype=np.uint8)
    y = (240 - img.shape[0]) // 2
    x = (300 - img.shape[1]) // 2
    tile[y:y+img.shape[0], x:x+img.shape[1]] = img

    cv2.putText(tile, path.name, (8, 265),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65,
                (0, 255, 0), 2)
    tiles.append(tile)

if not tiles:
    raise RuntimeError("No readable images found")

while len(tiles) < 12:
    tiles.append(np.zeros((280, 300, 3), dtype=np.uint8))

sheet = np.vstack([
    np.hstack(tiles[i:i+4])
    for i in range(0, 12, 4)
])

cv2.imwrite(str(output), sheet)
print(f"Saved: {output}")
