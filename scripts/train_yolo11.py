from __future__ import annotations

import argparse
import os
import shutil
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
DATASET_DIR = REPO_ROOT / "assets" / "derived_yolo11_shovel_popcorn"
DATA_CONFIG = DATASET_DIR / "data.yaml"
RESULTS_DIR = REPO_ROOT / "model_train_results"
WEIGHTS_DIR = REPO_ROOT / "weights"
MODEL_SPEC = "yolo11s.pt"
EXPERIMENT_ID = "20260331_01"
EXPERIMENT_NAME = f"yolo11_shovel_popcorn_{EXPERIMENT_ID}"
EXPORTED_WEIGHTS_NAME = f"shovel_popcorn_{EXPERIMENT_ID}"
WANDB_PROJECT = "yolo11_shovel_popcorn"
WANDB_ENTITY = "zihengkang_astribot"
WANDB_MODE = "online"
WANDB_API_KEY = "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"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a YOLO11 model on shovel_popcorn.")
    parser.add_argument("--data", type=Path, default=DATA_CONFIG)
    parser.add_argument("--model", default=MODEL_SPEC)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--device", default="0")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--warmup-epochs", type=float, default=3.0)
    parser.add_argument("--lr", "--lr0", dest="lr0", type=float, default=0.05)
    parser.add_argument("--lrf", type=float, default=0.1)
    parser.add_argument("--cos-lr", action="store_true")
    parser.add_argument("--cache", action="store_true", default=True)
    parser.add_argument("--project", type=Path, default=RESULTS_DIR)
    parser.add_argument("--name", default=EXPERIMENT_NAME)
    parser.add_argument("--wandb", choices=("off", "on", "offline"), default="on")
    return parser.parse_args()


def configure_project_local_dirs(repo_root: Path) -> dict[str, str]:
    # Keep generated W&B run files in-repo for inspection, but let cache/config use W&B defaults.
    env = {
        "YOLO_CONFIG_DIR": str(repo_root / ".config"),
        "WANDB_DIR": os.environ.get("WANDB_DIR", str(repo_root / "wandb")),
    }
    project_dirs = [
        Path(env["YOLO_CONFIG_DIR"]),
        WEIGHTS_DIR,
        RESULTS_DIR,
        Path(env["WANDB_DIR"]),
    ]
    for path_dir in project_dirs:
        path_dir.mkdir(parents=True, exist_ok=True)
    return env


def configure_wandb(mode: str) -> dict[str, str]:
    env = {
        "WANDB_PROJECT": os.environ.get("WANDB_PROJECT", WANDB_PROJECT),
        "WANDB_ENTITY": os.environ.get("WANDB_ENTITY", WANDB_ENTITY),
        "WANDB_MODE": "offline" if mode == "offline" else os.environ.get("WANDB_MODE", WANDB_MODE),
    }
    wandb_enabled = mode in ("on", "offline")
    if wandb_enabled:
        api_key = os.environ.get("WANDB_API_KEY", WANDB_API_KEY)
        if api_key is None and mode == "on":
            raise RuntimeError("WANDB_API_KEY is required when --wandb=on")
        if api_key:
            env["WANDB_API_KEY"] = api_key
    return env


def resolve_model_spec(model: str) -> str:
    model_path = Path(model)
    is_simple_name = (model_path.parent == Path('.')) and (model_path.is_absolute() is False)
    if is_simple_name:
        return str(WEIGHTS_DIR / model_path.name)
    return str(model_path)


def export_training_weights(run_dir: Path) -> Path:
    source_dir = run_dir / "weights"
    exported_dir = WEIGHTS_DIR / EXPORTED_WEIGHTS_NAME
    exported_dir.mkdir(parents=True, exist_ok=True)

    for filename in ("best.pt", "last.pt"):
        source_path = source_dir / filename
        if source_path.exists() is False:
            raise FileNotFoundError(f"Missing training checkpoint: {source_path}")
        shutil.copy2(source_path, exported_dir / filename)
    return exported_dir


def build_train_kwargs(args: argparse.Namespace, data_path: Path) -> dict[str, object]:
    return {
        "data": str(data_path),
        "epochs": args.epochs,
        "imgsz": args.imgsz,
        "batch": args.batch,
        "device": args.device,
        "workers": args.workers,
        "patience": args.patience,
        "warmup_epochs": args.warmup_epochs,
        "lr0": args.lr0,
        "lrf": args.lrf,
        "cos_lr": args.cos_lr,
        "cache": args.cache,
        "project": str(args.project.resolve()),
        "name": args.name,
    }


def main() -> int:
    args = parse_args()
    data_path = args.data.resolve()
    if data_path.exists() is False:
        raise FileNotFoundError(f"Missing dataset yaml: {data_path}")

    os.chdir(REPO_ROOT)
    os.environ.update(configure_project_local_dirs(REPO_ROOT))
    os.environ.update(configure_wandb(args.wandb))

    from ultralytics import YOLO
    from ultralytics.utils import SETTINGS

    wandb_enabled = args.wandb in ("on", "offline")
    SETTINGS.update(
        {
            "wandb": wandb_enabled,
            "weights_dir": str(WEIGHTS_DIR),
            "runs_dir": str(args.project.resolve()),
        }
    )

    train_kwargs = build_train_kwargs(args, data_path)
    model_spec = resolve_model_spec(args.model)

    print(f"dataset_yaml={data_path}")
    print(f"model_spec={model_spec}")
    print(f"results_dir={args.project.resolve() / args.name}")
    print(f"exported_weights_dir={WEIGHTS_DIR / EXPORTED_WEIGHTS_NAME}")

    if args.wandb == "off":
        model = YOLO(model_spec)
        model.train(**train_kwargs)
        exported_dir = export_training_weights(model.trainer.save_dir)
        print(f"exported_weights={exported_dir}")
        return 0

    import wandb

    with wandb.init(
        project=os.environ["WANDB_PROJECT"],
        entity=os.environ["WANDB_ENTITY"],
        name=args.name,
        job_type="train",
        mode=os.environ["WANDB_MODE"],
        dir=os.environ["WANDB_DIR"],
        config=train_kwargs,
    ):
        model = YOLO(model_spec)
        model.train(**train_kwargs)
        exported_dir = export_training_weights(model.trainer.save_dir)
    print(f"exported_weights={exported_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
