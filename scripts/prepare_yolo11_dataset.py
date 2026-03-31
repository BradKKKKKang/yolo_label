from __future__ import annotations

import argparse
import csv
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence


REPO_ROOT = Path(__file__).resolve().parents[1]
SOURCE_ROOT = REPO_ROOT / "assets" / "shovel_popcorn"
OUTPUT_DATASET_DIR = REPO_ROOT / "assets" / "derived_yolo11_shovel_popcorn"
EXCLUDED_SESSIONS = ("11021642_003",)
FRAME_GLOB = "frame_*.jpg"


@dataclass(frozen=True)
class Sample:
    session_id: str
    episode_name: str
    frame_name: str
    image_path: Path
    label_path: Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare a YOLO11 training dataset.")
    parser.add_argument("--root", type=Path, default=SOURCE_ROOT)
    parser.add_argument("--out-dir", type=Path, default=OUTPUT_DATASET_DIR)
    parser.add_argument("--train-count", type=int, default=500)
    parser.add_argument(
        "--exclude-session",
        action="append",
        default=list(EXCLUDED_SESSIONS),
        help="Session IDs to exclude. Repeatable.",
    )
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def load_class_names(root: Path) -> list[str]:
    classes_path = root / "predefined_classes.txt"
    if not classes_path.exists():
        raise FileNotFoundError(f"Missing class definition file: {classes_path}")
    class_names = [line.strip() for line in classes_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not class_names:
        raise ValueError(f"No class names found in: {classes_path}")
    return class_names


def validate_label_line(label_path: Path, line_number: int, line: str, num_classes: int) -> None:
    parts = line.split()
    if len(parts) != 5:
        raise ValueError(
            f"{label_path}: line {line_number} must have 5 fields, got {len(parts)}"
        )

    try:
        class_id = int(parts[0])
    except ValueError as exc:
        raise ValueError(f"{label_path}: line {line_number} class_id is not an integer") from exc

    if not (0 <= class_id < num_classes):
        raise ValueError(
            f"{label_path}: line {line_number} class_id={class_id} is outside [0, {num_classes - 1}]"
        )

    try:
        x_center, y_center, width, height = [float(value) for value in parts[1:]]
    except ValueError as exc:
        raise ValueError(f"{label_path}: line {line_number} has a non-float coordinate") from exc

    if not (0.0 <= x_center <= 1.0):
        raise ValueError(f"{label_path}: line {line_number} x_center={x_center} outside [0, 1]")
    if not (0.0 <= y_center <= 1.0):
        raise ValueError(f"{label_path}: line {line_number} y_center={y_center} outside [0, 1]")
    if not (0.0 < width <= 1.0):
        raise ValueError(f"{label_path}: line {line_number} width={width} outside (0, 1]")
    if not (0.0 < height <= 1.0):
        raise ValueError(f"{label_path}: line {line_number} height={height} outside (0, 1]")


def validate_label_file(label_path: Path, num_classes: int) -> None:
    lines = [line.strip() for line in label_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    for line_number, line in enumerate(lines, start=1):
        validate_label_line(label_path, line_number, line, num_classes)


def iter_samples(root: Path, excluded_sessions: set[str], num_classes: int) -> list[Sample]:
    samples: list[Sample] = []
    for session_dir in sorted(root.iterdir()):
        if not session_dir.is_dir() or session_dir.name in excluded_sessions or session_dir.name == "_manifests":
            continue
        video_root = session_dir / "videos" / "chunk-000" / "images_dict.head.rgb"
        if not video_root.exists():
            continue
        for episode_dir in sorted(video_root.iterdir()):
            if not episode_dir.is_dir() or not episode_dir.name.startswith("episode_"):
                continue
            for image_path in sorted(episode_dir.glob(FRAME_GLOB)):
                label_path = image_path.with_suffix(".txt")
                if not label_path.exists():
                    continue
                validate_label_file(label_path, num_classes)
                samples.append(
                    Sample(
                        session_id=session_dir.name,
                        episode_name=episode_dir.name,
                        frame_name=image_path.name,
                        image_path=image_path,
                        label_path=label_path,
                    )
                )
    return samples


def ensure_clean_out_dir(out_dir: Path, force: bool) -> None:
    if out_dir.exists():
        if not force:
            raise FileExistsError(f"Output directory already exists: {out_dir}. Use --force to overwrite.")
        shutil.rmtree(out_dir)
    (out_dir / "images" / "train").mkdir(parents=True, exist_ok=True)
    (out_dir / "images" / "val").mkdir(parents=True, exist_ok=True)
    (out_dir / "labels" / "train").mkdir(parents=True, exist_ok=True)
    (out_dir / "labels" / "val").mkdir(parents=True, exist_ok=True)


def flattened_name(sample: Sample) -> str:
    return f"{sample.session_id}__{sample.episode_name}__{sample.frame_name}"


def copy_sample(sample: Sample, split: str, out_dir: Path) -> tuple[Path, Path]:
    output_image_path = out_dir / "images" / split / flattened_name(sample)
    output_label_path = out_dir / "labels" / split / flattened_name(sample).replace(".jpg", ".txt")
    shutil.copy2(sample.image_path, output_image_path)
    shutil.copy2(sample.label_path, output_label_path)
    return output_image_path, output_label_path


def write_data_yaml(out_dir: Path, class_names: Sequence[str]) -> Path:
    data_yaml = out_dir / "data.yaml"
    lines = [
        f"path: {out_dir}",
        "train: images/train",
        "val: images/val",
        "names:",
    ]
    lines.extend([f"  {idx}: {name}" for idx, name in enumerate(class_names)])
    data_yaml.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return data_yaml


def write_manifest(rows: Iterable[dict[str, str]], out_dir: Path) -> Path:
    manifest_path = out_dir / "split_manifest.csv"
    fieldnames = [
        "split",
        "session_id",
        "episode_name",
        "frame_name",
        "source_image_path",
        "source_label_path",
        "output_image_path",
        "output_label_path",
    ]
    with manifest_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    return manifest_path


def main() -> int:
    args = parse_args()
    root = args.root.resolve()
    out_dir = args.out_dir.resolve()
    train_count = args.train_count
    class_names = load_class_names(root)
    samples = iter_samples(root, set(args.exclude_session), len(class_names))

    if train_count <= 0:
        raise ValueError("--train-count must be > 0")
    if len(samples) <= train_count:
        raise ValueError(
            f"Need more than {train_count} samples to create a non-empty val split, found {len(samples)}"
        )

    ensure_clean_out_dir(out_dir, force=args.force)

    manifest_rows: list[dict[str, str]] = []
    for index, sample in enumerate(samples):
        split = "train" if index < train_count else "val"
        output_image_path, output_label_path = copy_sample(sample, split, out_dir)
        manifest_rows.append(
            {
                "split": split,
                "session_id": sample.session_id,
                "episode_name": sample.episode_name,
                "frame_name": sample.frame_name,
                "source_image_path": str(sample.image_path),
                "source_label_path": str(sample.label_path),
                "output_image_path": str(output_image_path),
                "output_label_path": str(output_label_path),
            }
        )

    data_yaml = write_data_yaml(out_dir, class_names)
    manifest = write_manifest(manifest_rows, out_dir)

    print(f"total_samples={len(samples)}")
    print(f"train_samples={train_count}")
    print(f"val_samples={len(samples) - train_count}")
    print(f"data_yaml={data_yaml}")
    print(f"manifest={manifest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
