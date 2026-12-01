"""Scene-grouped folds of the current train and val chips. The test split is left unchanged."""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

N_FOLDS = 5
METRIC_FIELDS = (
    "epoch",
    "val_score",
    "val_oil_dice",
    "val_oil_precision",
    "val_oil_recall",
    "val_lookalike_predicted_oil_area",
    "val_lookalike_fp_rate",
    "val_no_oil_predicted_oil_area",
    "val_no_oil_fp_rate",
)


def train_sample_ids(manifest_csv) -> set[str]:
    with open(manifest_csv, newline="", encoding="utf-8") as handle:
        return {row["sample_id"] for row in csv.DictReader(handle) if row["split"] == "train"}


def _assign_scenes(scenes: list[dict], n_folds: int) -> dict[str, int]:
    """Balance lookalike scenes, then chip count, within each stratum."""
    fold_of = {}
    for has_lookalike in (True, False):
        group = [scene for scene in scenes if scene["has_lookalike"] is has_lookalike]
        group.sort(key=lambda scene: (-scene["n_chips"], scene["scene_id"]))
        chips = [0] * n_folds
        counts = [0] * n_folds
        for scene in group:
            fold = min(range(n_folds), key=lambda i: (counts[i], chips[i], i))
            fold_of[scene["scene_id"]] = fold
            chips[fold] += scene["n_chips"]
            counts[fold] += 1
    return fold_of


def _val_crop_rows(manifest_rows: list[dict], data_root: Path) -> list[dict]:
    from src.data import prepare_mask, read_tif

    rows = []
    val_rows = [row for row in manifest_rows if row["split"] == "val"]
    for index, row in enumerate(val_rows, start=1):
        mask = prepare_mask(read_tif(data_root / row["mask_path"]))
        height, width = mask.shape
        for y in range(0, height - 512 + 1, 512):
            for x in range(0, width - 512 + 1, 512):
                oil_pixels = int(mask[y : y + 512, x : x + 512].sum())
                rows.append({
                    "image_id": row["sample_id"],
                    "category": row["class_name"],
                    "scene_product_id": row["scene_id"],
                    "image_path": row["image_path"],
                    "mask_path": row["mask_path"],
                    "image_height": height,
                    "image_width": width,
                    "x": x,
                    "y": y,
                    "crop_width": 512,
                    "crop_height": 512,
                    "crop_size": 512,
                    "oil_pixel_count": oil_pixels,
                    "contains_oil": oil_pixels > 0,
                    "split": "val",
                })
        if index % 50 == 0 or index == len(val_rows):
            print(f"val crops {index}/{len(val_rows)}", flush=True)
    return rows


def _write_csv(path: Path, rows: list[dict], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def build(manifest_csv: Path, crop_manifest_csv: Path, data_root: Path, out_dir: Path, n_folds: int = N_FOLDS) -> None:
    ready = out_dir / "READY"
    if ready.is_file():
        print(f"folds already built: {out_dir}")
        return

    with manifest_csv.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        manifest_fields = list(reader.fieldnames or [])
        manifest_rows = list(reader)
    with crop_manifest_csv.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        crop_fields = list(reader.fieldnames)
        crop_rows = list(reader)

    by_scene = defaultdict(lambda: {"n_chips": 0, "has_lookalike": False, "scene_id": ""})
    for row in manifest_rows:
        if row["split"] not in {"train", "val"}:
            continue
        scene = by_scene[row["scene_id"]]
        scene["scene_id"] = row["scene_id"]
        scene["n_chips"] += 1
        scene["has_lookalike"] = scene["has_lookalike"] or row["class_name"] == "lookalike"
    fold_of = _assign_scenes(list(by_scene.values()), n_folds)

    if any(row.get("split") == "val" for row in crop_rows):
        print(f"using {len(crop_rows)} crop rows from {crop_manifest_csv.name}", flush=True)
    else:
        print("building val crop rows", flush=True)
        val_crops = _val_crop_rows(manifest_rows, data_root)
        for row in val_crops:
            row["contains_oil"] = str(bool(row["contains_oil"]))
        crop_rows.extend(val_crops)

    out_dir.mkdir(parents=True, exist_ok=True)
    assignment = []
    for scene_id, fold in sorted(fold_of.items()):
        scene = by_scene[scene_id]
        assignment.append({
            "scene_id": scene_id,
            "fold": fold,
            "has_lookalike": scene["has_lookalike"],
            "n_chips": scene["n_chips"],
        })
    _write_csv(out_dir / "scenes.csv", assignment, ["scene_id", "fold", "has_lookalike", "n_chips"])

    for fold in range(n_folds):
        fold_dir = out_dir / f"fold_{fold}"
        manifest = []
        for row in manifest_rows:
            copied = dict(row)
            if copied["split"] in {"train", "val"}:
                copied["split"] = "val" if fold_of[copied["scene_id"]] == fold else "train"
            manifest.append(copied)
        crops = []
        for row in crop_rows:
            copied = dict(row)
            copied["split"] = "val" if fold_of[copied["scene_product_id"]] == fold else "train"
            crops.append(copied)
        _write_csv(fold_dir / "manifest.csv", manifest, manifest_fields)
        _write_csv(fold_dir / "crop_manifest.csv", crops, crop_fields)
        n_val = sum(row["split"] == "val" for row in manifest)
        n_train = sum(row["split"] == "train" for row in manifest)
        print(f"fold {fold}: train images={n_train} val images={n_val} crops={len(crops)}", flush=True)

    (out_dir / "folds.json").write_text(json.dumps({"n_folds": n_folds, "fold_of_scene": fold_of}, indent=2))
    ready.write_text("ok\n")
    print(f"wrote {out_dir}")


def best_fold_metrics(metrics_csv: Path) -> dict:
    with metrics_csv.open(newline="", encoding="utf-8") as handle:
        rows = [row for row in csv.DictReader(handle) if row.get("val_score")]
    if not rows:
        raise ValueError(f"No validation rows in {metrics_csv}")
    best = max(rows, key=lambda row: float(row["val_score"]))
    chosen = {"epoch": int(best["epoch"]) + 1}
    for field in METRIC_FIELDS[1:]:
        chosen[field] = float(best[field])
    return chosen


def write_fold_result(metrics_csv: Path, destination: Path, fold: int) -> dict:
    result = best_fold_metrics(metrics_csv)
    result["fold"] = fold
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(result, indent=2))
    return result


def summarize_tag(fold_dir: Path, n_folds: int = N_FOLDS) -> dict | None:
    rows = []
    for fold in range(n_folds):
        path = fold_dir / f"fold_{fold}.json"
        if not path.is_file():
            print(f"{fold_dir.name}: {len(rows)}/{n_folds} folds complete")
            return None
        rows.append(json.loads(path.read_text()))
    summary = {"n_folds": n_folds, "folds": rows, "mean": {}, "std": {}}
    for field in METRIC_FIELDS:
        values = np.array([row[field] for row in rows], dtype=np.float64)
        summary["mean"][field] = float(values.mean())
        summary["std"][field] = float(values.std(ddof=1)) if len(values) > 1 else 0.0
    (fold_dir / "mean.json").write_text(json.dumps(summary, indent=2))
    mean = summary["mean"]
    std = summary["std"]
    print(
        f"FOLD MEAN {fold_dir.name}  "
        f"epoch={mean['epoch']:.1f}±{std['epoch']:.1f}  "
        f"val_score={mean['val_score']:.4f}±{std['val_score']:.4f}  "
        f"dice={mean['val_oil_dice']:.4f}±{std['val_oil_dice']:.4f}  "
        f"recall={mean['val_oil_recall']:.4f}±{std['val_oil_recall']:.4f}  "
        f"precision={mean['val_oil_precision']:.4f}±{std['val_oil_precision']:.4f}  "
        f"lk_area={mean['val_lookalike_predicted_oil_area']:.4f}±{std['val_lookalike_predicted_oil_area']:.4f}  "
        f"lk_fp={mean['val_lookalike_fp_rate']:.4f}±{std['val_lookalike_fp_rate']:.4f}  "
        f"no_oil_area={mean['val_no_oil_predicted_oil_area']:.4f}±{std['val_no_oil_predicted_oil_area']:.4f}"
    )
    return summary


def main():
    parser = argparse.ArgumentParser(description="Build or summarize scene-grouped folds")
    sub = parser.add_subparsers(dest="command", required=True)

    build_parser = sub.add_parser("build")
    build_parser.add_argument("--manifest-csv", type=Path, required=True)
    build_parser.add_argument("--crop-manifest-csv", type=Path, required=True)
    build_parser.add_argument("--data-root", type=Path, required=True)
    build_parser.add_argument("--out-dir", type=Path, required=True)
    build_parser.add_argument("--n-folds", type=int, default=N_FOLDS)

    record_parser = sub.add_parser("record")
    record_parser.add_argument("--metrics-csv", type=Path, required=True)
    record_parser.add_argument("--destination", type=Path, required=True)
    record_parser.add_argument("--fold", type=int, required=True)
    record_parser.add_argument("--summary-dir", type=Path, required=True)

    args = parser.parse_args()
    if args.command == "build":
        build(args.manifest_csv, args.crop_manifest_csv, args.data_root, args.out_dir, args.n_folds)
        return
    result = write_fold_result(args.metrics_csv, args.destination, args.fold)
    print(
        f"fold={args.fold} epoch={result['epoch']} "
        f"val_score={result['val_score']:.4f} dice={result['val_oil_dice']:.4f} "
        f"lk_area={result['val_lookalike_predicted_oil_area']:.4f}"
    )
    summarize_tag(args.summary_dir)


if __name__ == "__main__":
    main()
