from pathlib import Path
import csv
import cv2

ROOT = Path(__file__).resolve().parents[3]
DATASET = ROOT / "real_coin_dataset" / "data"
PREPROCESSED = ROOT / "data" / "preprocessed" / "real_coin_dataset"
REPORT_DIR = ROOT / "results" / "preprocessing"
REPORT_DIR.mkdir(parents=True, exist_ok=True)

stages = ["gray", "flattened", "smoothed", "mask", "cleaned_mask"]
splits = ["train", "validation", "test"]
rows = []

for split in splits:
    metadata_path = DATASET / split / "metadata.csv"

    with metadata_path.open("r", encoding="utf-8-sig", newline="") as f:
        records = list(csv.DictReader(f))

    for stage in stages:
        folder = PREPROCESSED / split / stage
        valid = 0
        missing = 0
        unreadable = 0

        for record in records:
            filename = record["file_name"]
            image_path = folder / filename

            if not image_path.exists():
                missing += 1
                continue

            image = cv2.imread(str(image_path), cv2.IMREAD_UNCHANGED)
            if image is None:
                unreadable += 1
            else:
                valid += 1

        rows.append({
            "split": split,
            "stage": stage,
            "expected": len(records),
            "valid": valid,
            "missing": missing,
            "unreadable": unreadable,
            "status": "PASS" if valid == len(records) else "CHECK"
        })

report = REPORT_DIR / "dataset_quality_report.csv"

with report.open("w", encoding="utf-8-sig", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)

print("\n========== DATASET QUALITY CHECK ==========")
for row in rows:
    print(
        f'{row["split"]:10} | {row["stage"]:13} | '
        f'{row["valid"]}/{row["expected"]} valid | '
        f'missing={row["missing"]} | unreadable={row["unreadable"]} | '
        f'{row["status"]}'
    )

print(f"\nReport saved: {report}")
