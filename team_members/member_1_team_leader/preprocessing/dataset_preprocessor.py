from pathlib import Path
import csv
import cv2

from team_members.member_1_team_leader.integration.pipeline import preprocess

ROOT = Path(__file__).resolve().parents[3]
DATASET = ROOT / "real_coin_dataset" / "data"
OUTPUT = ROOT / "data" / "preprocessed" / "real_coin_dataset"
REPORT = ROOT / "results" / "preprocessing" / "real_dataset_report.csv"

SPLITS = ("train", "validation", "test")
STAGES = ("gray", "flattened", "smoothed", "mask", "cleaned_mask")


def main():
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.mkdir(parents=True, exist_ok=True)

    report_rows = []

    for split in SPLITS:
        split_dir = DATASET / split
        metadata_file = split_dir / "metadata.csv"

        if not metadata_file.exists():
            print(f"[SKIP] Missing metadata: {metadata_file}")
            continue

        with metadata_file.open("r", encoding="utf-8-sig", newline="") as f:
            records = list(csv.DictReader(f))

        print(f"\nProcessing {split}: {len(records)} records")

        for index, record in enumerate(records, start=1):
            filename = record["file_name"]
            image_path = split_dir / filename

            row = {
                "split": split,
                "file_name": filename,
                "coin_id": record.get("coin_id", ""),
                "coin_type": record.get("coin_type", ""),
                "side": record.get("side", ""),
                "camera": record.get("camera", ""),
                "status": "failed",
                "width": "",
                "height": "",
            }

            image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)

            if image is None:
                row["status"] = "unreadable"
                report_rows.append(row)
                continue

            try:
                stages = preprocess(image)
                height, width = image.shape[:2]

                row["width"] = width
                row["height"] = height

                for stage in STAGES:
                    stage_dir = OUTPUT / split / stage
                    stage_dir.mkdir(parents=True, exist_ok=True)

                    output_path = stage_dir / filename
                    if not cv2.imwrite(str(output_path), stages[stage]):
                        raise RuntimeError(f"Could not save {output_path}")

                row["status"] = "success"

            except Exception as error:
                row["status"] = f"error: {error}"

            report_rows.append(row)

            if index % 50 == 0:
                print(f"  {index}/{len(records)} processed")

        print(f"Finished {split}")

    with REPORT.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=report_rows[0].keys())
        writer.writeheader()
        writer.writerows(report_rows)

    successful = sum(r["status"] == "success" for r in report_rows)
    failed = len(report_rows) - successful

    print("\n========== PREPROCESSING SUMMARY ==========")
    print(f"Total records: {len(report_rows)}")
    print(f"Successful: {successful}")
    print(f"Failed: {failed}")
    print(f"Output: {OUTPUT}")
    print(f"Report: {REPORT}")


if __name__ == "__main__":
    main()
