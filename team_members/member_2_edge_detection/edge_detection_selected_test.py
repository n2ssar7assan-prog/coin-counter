from pathlib import Path
import csv
import cv2
import numpy as np

from team_members.member_2_edge_detection.canny.canny import canny_edges

ROOT = Path(__file__).resolve().parents[2]

INPUT = ROOT / "data" / "preprocessed" / "real_coin_dataset" / "train" / "smoothed"
OUTPUT = ROOT / "results" / "real_dataset" / "edge_detection" / "selected_samples"

FILES = [
    "IMG_0011.jpg",
    "IMG_0014.jpg",
    "IMG_0015.jpg",
    "IMG_0018.jpg",
    "IMG_0021.jpg",
]

OUTPUT.mkdir(parents=True, exist_ok=True)
rows = []

for filename in FILES:
    path = INPUT / filename
    gray = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)

    if gray is None:
        print(f"Missing image: {filename}")
        continue

    # Sobel
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    sobel = cv2.convertScaleAbs(cv2.magnitude(gx, gy))

    # Prewitt
    kx = np.array([[-1, 0, 1], [-1, 0, 1], [-1, 0, 1]], np.float32)
    ky = np.array([[-1, -1, -1], [0, 0, 0], [1, 1, 1]], np.float32)

    px = cv2.filter2D(gray, cv2.CV_32F, kx)
    py = cv2.filter2D(gray, cv2.CV_32F, ky)
    prewitt = cv2.convertScaleAbs(cv2.magnitude(px, py))

    # Canny
    canny = canny_edges(gray)

    results = {
        "sobel": sobel,
        "prewitt": prewitt,
        "canny": canny,
    }

    for method, result in results.items():
        if method in ("sobel", "prewitt"):
            _, binary = cv2.threshold(result, 50, 255, cv2.THRESH_BINARY)
        else:
            binary = result

        folder = OUTPUT / method
        folder.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(folder / filename), binary)

        percentage = 100 * np.count_nonzero(binary) / binary.size

        rows.append({
            "image": filename,
            "method": method,
            "edge_percentage": round(percentage, 3),
        })

    print(f"Processed: {filename}")

report = OUTPUT / "selected_edge_report.csv"

with report.open("w", newline="", encoding="utf-8-sig") as f:
    writer = csv.DictWriter(f, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)

print("\nSelected image testing completed.")
print(f"Results: {OUTPUT}")
print(f"Report: {report}")
