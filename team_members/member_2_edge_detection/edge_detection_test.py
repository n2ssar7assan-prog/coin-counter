
from pathlib import Path
import csv
import cv2
import numpy as np

from team_members.member_2_edge_detection.canny.canny import canny_edges

ROOT = Path(__file__).resolve().parents[2]
INPUT = ROOT / "data" / "preprocessed" / "real_coin_dataset" / "train" / "smoothed"OUTPUT = ROOT / "results" / "real_dataset" / "edge_detection"

OUTPUT.mkdir(parents=True, exist_ok=True)

METHODS = ["sobel", "prewitt", "canny"]
LIMIT = 30

# Threshold used to convert Sobel and Prewitt magnitude maps
# into binary edge maps.
EDGE_THRESHOLD = 50

rows = []

images = sorted(INPUT.glob("*"))[:LIMIT]

if not images:
    raise FileNotFoundError(f"No images found in {INPUT}")

processed_images = 0

for path in images:
    gray = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)

    if gray is None:
        print(f"Skipped unreadable image: {path.name}")
        continue

    # ---------------- SOBEL ----------------
    gx_sobel = cv2.Sobel(
        gray, cv2.CV_32F, 1, 0, ksize=3
    )
    gy_sobel = cv2.Sobel(
        gray, cv2.CV_32F, 0, 1, ksize=3
    )

    sobel_magnitude = cv2.magnitude(gx_sobel, gy_sobel)
    sobel = cv2.convertScaleAbs(sobel_magnitude)

    # ---------------- PREWITT ----------------
    kernel_x = np.array(
        [[-1, 0, 1],
         [-1, 0, 1],
         [-1, 0, 1]],
        dtype=np.float32
    )

    kernel_y = np.array(
        [[-1, -1, -1],
         [0, 0, 0],
         [1, 1, 1]],
        dtype=np.float32
    )

    gx_prewitt = cv2.filter2D(
        gray, cv2.CV_32F, kernel_x
    )
    gy_prewitt = cv2.filter2D(
        gray, cv2.CV_32F, kernel_y
    )

    prewitt_magnitude = cv2.magnitude(
        gx_prewitt, gy_prewitt
    )
    prewitt = cv2.convertScaleAbs(prewitt_magnitude)

    # ---------------- CANNY ----------------
    canny = canny_edges(gray)

    # ---------------- BINARY EDGE MAPS ----------------
    results = {
        "sobel": sobel,
        "prewitt": prewitt,
        "canny": canny
    }

    for method, result in results.items():

        if method in ("sobel", "prewitt"):
            _, binary_edges = cv2.threshold(
                result,
                EDGE_THRESHOLD,
                255,
                cv2.THRESH_BINARY
            )
        else:
            binary_edges = result

        # Save original magnitude/edge result
        folder = OUTPUT / method
        folder.mkdir(parents=True, exist_ok=True)

        cv2.imwrite(
            str(folder / path.name),
            result
        )

        # Save binary edge map for fairer density comparison
        binary_folder = OUTPUT / f"{method}_binary"
        binary_folder.mkdir(parents=True, exist_ok=True)

        cv2.imwrite(
            str(binary_folder / path.name),
            binary_edges
        )

        edge_pixels = int(np.count_nonzero(binary_edges))
        total_pixels = int(binary_edges.size)

        edge_percentage = (
            100.0 * edge_pixels / total_pixels
        )

        rows.append({
            "image": path.name,
            "method": method,
            "threshold": (
                EDGE_THRESHOLD
                if method in ("sobel", "prewitt")
                else "Canny"
            ),
            "edge_pixels": edge_pixels,
            "total_pixels": total_pixels,
            "edge_percentage": round(edge_percentage, 3),
            "status": "OK"
        })

    processed_images += 1
    print(f"Processed: {path.name}")

# ---------------- SAVE REPORT ----------------
report = OUTPUT / "edge_detection_report.csv"

if rows:
    with report.open(
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as f:
        writer = csv.DictWriter(
            f,
            fieldnames=rows[0].keys()
        )
        writer.writeheader()
        writer.writerows(rows)

# ---------------- SUMMARY ----------------
print("\n========== EDGE DETECTION SUMMARY ==========")
print(f"Images processed: {processed_images}")
print(f"Methods: {', '.join(METHODS)}")
print(f"Threshold: {EDGE_THRESHOLD}")
print(f"Results: {OUTPUT}")
print(f"Report: {report}")
