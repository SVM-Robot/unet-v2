from __future__ import annotations

import argparse
from pathlib import Path
import json
import lightning as L
import torch
from lightning.pytorch.callbacks import EarlyStopping, ModelCheckpoint, Callback
from lightning.pytorch.loggers import CSVLogger, TensorBoardLogger

from src.lit_datamodule import OilSpillDataModule
from src.lit_module import OilSpillLitModule
from src.crop_sampling import CropSamplingConfig, load_crop_rows, select_training_crops
from src.model import FILM_SITE_GROUPS
from src.wind import WIND_MODES, WIND_NORMS, film_wind_dim, resolve_wind_mode


def _metric(metrics, key):
    value = metrics.get(key, float("nan"))
    try:
        return float(value)
    except (TypeError, ValueError):
        return float("nan")


class EpochPrinter(Callback):
    def __init__(self):
        self.rows = []

    def on_validation_epoch_end(self, trainer, pl_module):
        logged = getattr(pl_module, "last_val_metrics", {})
        row = {
            "epoch": trainer.current_epoch + 1,
            "train_loss": _metric(trainer.callback_metrics, "train_loss"),
            "train_dice": _metric(trainer.callback_metrics, "train_dice"),
            "val_loss": logged.get("val_loss", float("nan")),
            "val_oil_dice": logged.get("oil_dice", float("nan")),
            "val_oil_iou": logged.get("oil_iou", float("nan")),
            "val_oil_precision": logged.get("oil_precision", float("nan")),
            "val_oil_recall": logged.get("oil_recall", float("nan")),
            "val_oil_f1": logged.get("oil_f1", float("nan")),
            "val_lk_area": logged.get("lk_area", float("nan")),
            "val_no_oil_area": logged.get("no_oil_area", float("nan")),
            "val_score": logged.get("val_score", float("nan")),
        }
        self.rows.append(row)
        print(
            f"epoch={row['epoch']:03d} "
            f"train_loss={row['train_loss']:.4f} "
            f"train_dice={row['train_dice']:.4f} "
            f"val_loss={row['val_loss']:.4f} "
            f"val_oil_dice={row['val_oil_dice']:.4f} "
            f"val_oil_iou={row['val_oil_iou']:.4f} "
            f"val_oil_precision={row['val_oil_precision']:.4f} "
            f"val_oil_recall={row['val_oil_recall']:.4f} "
            f"val_oil_f1={row['val_oil_f1']:.4f} "
            f"val_lk_area={row['val_lk_area']:.4f} "
            f"val_no_oil_area={row['val_no_oil_area']:.4f} "
            f"val_score={row['val_score']:.4f}"
        )

    def on_fit_end(self, trainer, pl_module):
        valid = [row for row in self.rows if row["val_score"] == row["val_score"]]
        if not valid:
            return
        best = max(valid, key=lambda row: row["val_score"])
        print(
            f"best epoch={best['epoch']:03d} "
            f"train_loss={best['train_loss']:.4f} "
            f"train_dice={best['train_dice']:.4f} "
            f"val_loss={best['val_loss']:.4f} "
            f"val_oil_dice={best['val_oil_dice']:.4f} "
            f"val_oil_iou={best['val_oil_iou']:.4f} "
            f"val_oil_precision={best['val_oil_precision']:.4f} "
            f"val_oil_recall={best['val_oil_recall']:.4f} "
            f"val_oil_f1={best['val_oil_f1']:.4f} "
            f"val_lk_area={best['val_lk_area']:.4f} "
            f"val_no_oil_area={best['val_no_oil_area']:.4f} "
            f"val_score={best['val_score']:.4f}"
        )

def parse_args():
    parser = argparse.ArgumentParser(description="Train a simple UNet for SAR oil spill segmentation")
    parser.add_argument("--manifest-csv", type=str, required=True)
    parser.add_argument("--crop-size", type=int, default=512, help="Training and inference window size.")
    parser.add_argument("--crop-manifest-csv", type=str, required=True)
    parser.add_argument("--training-mode", choices=["oil_only", "hard_negative"], default="hard_negative")
    parser.add_argument("--max-empty-crops-per-oil-image", type=int, default=2)
    parser.add_argument("--max-crops-per-lk-image", type=int, default=2)
    parser.add_argument("--max-crops-per-no-oil-image", type=int, default=2)
    parser.add_argument("--max-positive-crops-per-image", type=int, default=None)
    parser.add_argument("--max-positive-crops-per-scene", type=int, default=None)
    parser.add_argument("--infer-overlap", type=float, default=0.25)
    parser.add_argument("--data-root", type=str, required=True)
    parser.add_argument("--classes", type=str, nargs="*", default=["oil", "lookalike", "no_oil"])
    parser.add_argument("--output-dir", type=str, default="runs/unet_impl1")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--image-bands", type=int, nargs="*", default=None, help="List of image bands to use (1-based indexing). If not specified, all bands will be used.")
    parser.add_argument("--single-crop", action="store_true", default=False, help="If set, only a single crop will be taken from each image. Otherwise, multiple crops will be taken.")
    parser.add_argument("--base-channels", type=int, default=16)
    parser.add_argument("--depth", type=int, default=4, help="UNet depth")
    parser.add_argument("--device", type=str, default=None, help="Device to use for training (e.g., 'cuda', 'cpu', 'mps'). If not specified, will use 'cuda' if available, otherwise 'cpu'.")
    parser.add_argument("--lwc", type=float, default=1.0)
    parser.add_argument("--loss", choices=["bce", "bce_dice"], default="bce")
    parser.add_argument("--empty-loss-weight", type=float, default=1.0, help="BCE weight on empty masks under bce_dice.")
    parser.add_argument("--lk-score-weight", type=float, default=1.0, help="Lookalike area penalty lambda in val_score = oil_dice - lambda * lk_area.")
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--batch-norm", action="store_true", default=False)
    parser.add_argument("--dropout-rate", type=float, default=0.0)
    parser.add_argument("--early-stopping", action="store_true", default=False)
    parser.add_argument("--lr-scheduler", action="store_true", default=False)
    parser.add_argument("--bi-upsample", action="store_true", default=False)
    parser.add_argument("--crop-cache-dir", type=str, default=None, help="Pre-extracted .npy crops. Omit to read GeoTIFF windows.")
    parser.add_argument("--wind-mode", choices=WIND_MODES, default="none")
    parser.add_argument("--wind-point-npz", type=str, default=None, help="Point u10/v10/speed file. Alone, this selects point_channels.")
    parser.add_argument("--wind-grid-npz", type=str, default=None, help="Grid u/v file for film_grid_flat, film_grid_cnn, and film_grid_stats.")
    parser.add_argument("--wind-norm", choices=WIND_NORMS, default="normal", help="normal is z-score. scale divides by sqrt(mean(u^2+v^2)).")
    parser.add_argument("--film-sites", choices=tuple(FILM_SITE_GROUPS), default="bottleneck", help="Where FiLM is applied. Ignored unless --wind-mode is a film mode.")
    parser.add_argument("--film-before-relu", action="store_true", default=False, help="Apply bottleneck FiLM after the last BatchNorm and before the last ReLU.")
    return parser.parse_args()


def _resolve_accelerator(device: str | None) -> tuple[str, int]:
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        return "gpu", 1
    if device == "mps":
        return "mps", 1
    return "cpu", 1


def main():
    args = parse_args()
    L.seed_everything(args.seed, workers=True)
    torch.set_float32_matmul_precision("high")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "train_args.json").write_text(json.dumps(vars(args), indent=2))

    sampling = CropSamplingConfig(
        crop_size=args.crop_size,
        stride=args.crop_size,
        training_mode=args.training_mode,
        max_empty_crops_per_oil_image=args.max_empty_crops_per_oil_image,
        max_crops_per_lk_image=args.max_crops_per_lk_image,
        max_crops_per_no_oil_image=args.max_crops_per_no_oil_image,
        seed=args.seed,
        max_positive_crops_per_image=args.max_positive_crops_per_image,
        max_positive_crops_per_scene=args.max_positive_crops_per_scene,
    )
    selected = select_training_crops(load_crop_rows(args.crop_manifest_csv), sampling)
    print(
        f"setup crops={len(selected)} "
        f"lk_cap={args.max_crops_per_lk_image} noil_cap={args.max_crops_per_no_oil_image} "
        f"seed={args.seed} loss={args.loss} epochs={args.epochs}"
    )
    accelerator, devices = _resolve_accelerator(args.device)
    wind_mode = resolve_wind_mode(args.wind_mode, args.wind_point_npz, args.wind_grid_npz)
    datamodule = OilSpillDataModule(
        manifest_csv=args.manifest_csv,
        crop_manifest_csv=args.crop_manifest_csv,
        data_root=args.data_root,
        sampling_config=sampling,
        output_dir=output_dir,
        classes=args.classes,
        batch_size=args.batch_size,
        image_bands=args.image_bands,
        num_workers=args.num_workers,
        pin_memory=(accelerator == "gpu"),
        crop_cache_dir=args.crop_cache_dir,
        wind_mode=wind_mode,
        wind_point_npz=args.wind_point_npz,
        wind_grid_npz=args.wind_grid_npz,
        wind_norm=args.wind_norm,
    )
    datamodule.setup()

    wind_dim = film_wind_dim(wind_mode, datamodule.wind_table)
    print(
        f"setup wind={wind_mode} norm={args.wind_norm} dim={wind_dim} "
        f"film_sites={args.film_sites} film_before_relu={args.film_before_relu} in_channels={datamodule.in_channels}"
    )

    model = OilSpillLitModule(
        in_channels=datamodule.in_channels,
        base_channels=args.base_channels,
        depth=args.depth,
        batch_norm=args.batch_norm,
        dropout_rate=args.dropout_rate,
        bi_upsample=args.bi_upsample,
        lr=args.lr,
        lwc=args.lwc,
        lr_scheduler=args.lr_scheduler,
        infer_crop_size=sampling.crop_size,
        infer_overlap=args.infer_overlap,
        loss_type=args.loss,
        wind_mode=wind_mode,
        wind_dim=wind_dim,
        film_sites=args.film_sites,
        wind_norm=args.wind_norm,
        empty_loss_weight=args.empty_loss_weight,
        lk_score_weight=args.lk_score_weight,
        film_before_relu=args.film_before_relu,
    )

    callbacks = [
        ModelCheckpoint(
            dirpath=output_dir,
            filename="best",
            monitor="val_score",
            mode="max",
            save_top_k=1,
            save_last=True,
            enable_version_counter=False,
        ),
        EpochPrinter(),
    ]
    if args.early_stopping:
        callbacks.append(
            EarlyStopping(
                monitor="val_score",
                mode="max",
                patience=10,
            )
        )

    loggers = [
        CSVLogger(save_dir=output_dir, name="logs"),
        TensorBoardLogger(save_dir=output_dir, name="tb_logs"),
    ]

    trainer = L.Trainer(
        max_epochs=args.epochs,
        accelerator=accelerator,
        devices=devices,
        default_root_dir=output_dir,
        callbacks=callbacks,
        logger=loggers,
        enable_progress_bar=False,
        enable_model_summary=False,
        num_sanity_val_steps=0,
    )

    trainer.fit(model, datamodule)





if __name__ == "__main__":
    main()
