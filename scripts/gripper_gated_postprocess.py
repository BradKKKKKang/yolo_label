from __future__ import annotations

import argparse
import copy
import importlib.util
import json
import math
import os
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from typing import Any

import cv2
import numpy as np
import polars as pl
from tqdm import tqdm


REPO_ROOT = Path(__file__).resolve().parents[1]
YOLO_BBOX_SCHEMA_VERSION = "yolo11_video_bbox/v2"
POSTPROCESS_MODE = "gripper_gated_gaze"
VALID_CLOSED_WHEN = {"high", "low"}
VALID_SELECTION_POLICIES = {"highest_score"}


@dataclass
class InputConfig:
    input_root: str
    annotation_dirname: str
    overlay_dirname: str
    dataset_root: str
    video_root_name: str
    data_root_name: str
    max_videos: int | None
    max_frames: int | None


@dataclass
class OutputConfig:
    output_root: str
    annotation_dirname: str
    overlay_dirname: str
    write_overlay_video: bool
    write_json: bool
    overwrite: bool
    fail_fast: bool


@dataclass
class GripperGateConfig:
    gripper_column: str
    threshold: float
    closed_when: str
    closed_label: str
    open_label: str
    selection_policy: str


@dataclass
class RuntimeConfig:
    input: InputConfig
    output: OutputConfig
    gripper_gate: GripperGateConfig


@dataclass
class AnnotationJob:
    annotation_path: Path
    relative_annotation_path: Path
    source_video_path: Path
    parquet_path: Path


@dataclass
class JobOutputPaths:
    annotation_path: Path
    overlay_video_path: Path


def resolve_path(path_value: str | None) -> Path | None:
    if path_value is None:
        return None
    path = Path(path_value).expanduser()
    if path.is_absolute() is False:
        path = (REPO_ROOT / path).resolve()
    return path


def configure_project_local_dirs() -> dict[str, str]:
    env = {
        "YOLO_CONFIG_DIR": str(REPO_ROOT / ".config"),
    }
    Path(env["YOLO_CONFIG_DIR"]).mkdir(parents=True, exist_ok=True)
    return env


def _load_python_module(module_path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location(module_path.stem, module_path)
    if spec is None or spec.loader is None:
        raise ValueError(f"Unable to load runtime config module from {module_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _ensure_directory_exists(name: str, path_value: str | None) -> None:
    if path_value is None:
        raise ValueError(f"{name} is required")
    path = resolve_path(path_value)
    assert path is not None
    if path.is_dir() is False:
        raise FileNotFoundError(f"{name} does not exist: {path}")


def load_runtime_config(config_path: str) -> RuntimeConfig:
    module_path = resolve_path(config_path)
    assert module_path is not None
    if module_path.exists() is False:
        raise FileNotFoundError(f"Runtime config file does not exist: {module_path}")
    module = _load_python_module(module_path)
    if hasattr(module, "CONFIG") is False:
        raise ValueError(f"Runtime config file must export CONFIG: {module_path}")
    raw_config = module.CONFIG
    if isinstance(raw_config, RuntimeConfig):
        config = raw_config
    elif isinstance(raw_config, dict):
        config = RuntimeConfig(
            input=InputConfig(**raw_config["input"]),
            output=OutputConfig(**raw_config["output"]),
            gripper_gate=GripperGateConfig(**raw_config["gripper_gate"]),
        )
    else:
        raise TypeError(f"Unsupported CONFIG type: {type(raw_config)}")
    return validate_runtime_config(config)


def validate_runtime_config(config: RuntimeConfig) -> RuntimeConfig:
    inputs = config.input
    output = config.output
    gate = config.gripper_gate

    _ensure_directory_exists("input_root", inputs.input_root)
    _ensure_directory_exists("dataset_root", inputs.dataset_root)
    if inputs.max_videos is not None and inputs.max_videos <= 0:
        raise ValueError("max_videos must be a positive integer when provided")
    if inputs.max_frames is not None and inputs.max_frames <= 0:
        raise ValueError("max_frames must be a positive integer when provided")
    inputs.annotation_dirname = inputs.annotation_dirname.strip()
    if inputs.annotation_dirname == "":
        raise ValueError("annotation_dirname must not be empty")
    inputs.overlay_dirname = inputs.overlay_dirname.strip()
    if inputs.overlay_dirname == "":
        raise ValueError("overlay_dirname must not be empty")
    inputs.video_root_name = inputs.video_root_name.strip() or "videos"
    inputs.data_root_name = inputs.data_root_name.strip() or "data"

    output.output_root = output.output_root.strip()
    if output.output_root == "":
        raise ValueError("output_root must not be empty")
    output.annotation_dirname = output.annotation_dirname.strip()
    if output.annotation_dirname == "":
        raise ValueError("output.annotation_dirname must not be empty")
    output.overlay_dirname = output.overlay_dirname.strip()
    if output.overlay_dirname == "":
        raise ValueError("output.overlay_dirname must not be empty")
    if output.write_overlay_video is False and output.write_json is False:
        raise ValueError("At least one of write_overlay_video or write_json must be True")

    gate.gripper_column = gate.gripper_column.strip()
    if gate.gripper_column == "":
        raise ValueError("gripper_column must not be empty")
    gate.closed_when = gate.closed_when.strip().lower()
    if gate.closed_when not in VALID_CLOSED_WHEN:
        raise ValueError(f"closed_when must be one of {sorted(VALID_CLOSED_WHEN)}, got {gate.closed_when}")
    gate.closed_label = gate.closed_label.strip()
    gate.open_label = gate.open_label.strip()
    if gate.closed_label == "" or gate.open_label == "":
        raise ValueError("closed_label and open_label must not be empty")
    if gate.closed_label.lower() == gate.open_label.lower():
        raise ValueError("closed_label and open_label must be different")
    gate.selection_policy = gate.selection_policy.strip().lower()
    if gate.selection_policy not in VALID_SELECTION_POLICIES:
        raise ValueError(
            f"selection_policy must be one of {sorted(VALID_SELECTION_POLICIES)}, got {gate.selection_policy}"
        )
    return config


def apply_overrides(config: RuntimeConfig, args: argparse.Namespace) -> RuntimeConfig:
    if args.max_videos is not None:
        config.input.max_videos = args.max_videos
    if args.max_frames is not None:
        config.input.max_frames = args.max_frames
    return validate_runtime_config(config)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser("YOLO11 gripper-gated postprocess", add_help=True)
    parser.add_argument(
        "--runtime-config",
        type=str,
        default="runtime_configs/yolo11_video_astribot_gripper_gated_default.py",
        help="Path to the runtime config Python file.",
    )
    parser.add_argument("--max-videos", type=int, default=None, help="Limit number of annotation jobs processed.")
    parser.add_argument("--max-frames", type=int, default=None, help="Limit number of frames processed per episode.")
    return parser


def ensure_parent_dir(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)


def write_json_document(document: dict[str, Any], path: Path) -> None:
    ensure_parent_dir(path)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(document, handle, indent=2)


def create_video_writer(path: Path, fps: float, width: int, height: int) -> cv2.VideoWriter:
    ensure_parent_dir(path)
    writer = cv2.VideoWriter(
        str(path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps if fps > 0 else 30.0,
        (width, height),
    )
    if writer.isOpened() is False:
        raise RuntimeError(f"Failed to open video writer for {path}")
    return writer


def compute_ref_point(width: int, height: int) -> np.ndarray:
    return np.array([width / 4.0, (3.0 * height) / 4.0], dtype=np.float32)


def draw_detections(
    frame_bgr: np.ndarray,
    boxes_xyxy: np.ndarray,
    scores: np.ndarray,
    labels: list[str],
    gaze_points_xy: np.ndarray,
) -> np.ndarray:
    overlay = frame_bgr.copy()
    height, width = overlay.shape[:2]
    ref_point = compute_ref_point(width, height)
    ref_x, ref_y = [int(round(value)) for value in ref_point.tolist()]

    cv2.drawMarker(
        overlay,
        (ref_x, ref_y),
        (0, 0, 0),
        markerType=cv2.MARKER_CROSS,
        markerSize=20,
        thickness=4,
        line_type=cv2.LINE_AA,
    )
    cv2.drawMarker(
        overlay,
        (ref_x, ref_y),
        (255, 255, 255),
        markerType=cv2.MARKER_CROSS,
        markerSize=16,
        thickness=2,
        line_type=cv2.LINE_AA,
    )
    cv2.circle(overlay, (ref_x, ref_y), 9, (0, 0, 0), 2, cv2.LINE_AA)
    cv2.circle(overlay, (ref_x, ref_y), 7, (255, 255, 255), 1, cv2.LINE_AA)

    for box, score, label, gaze_point in zip(boxes_xyxy, scores, labels, gaze_points_xy):
        x1, y1, x2, y2 = [int(round(value)) for value in box.tolist()]
        cv2.rectangle(overlay, (x1, y1), (x2, y2), (0, 255, 0), 2)
        text = f"{label} {score:.2f}"
        (text_width, text_height), baseline = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        text_top = max(0, y1 - text_height - baseline - 6)
        text_bottom = min(overlay.shape[0], text_top + text_height + baseline + 6)
        text_right = min(overlay.shape[1], x1 + text_width + 8)
        cv2.rectangle(overlay, (x1, text_top), (text_right, text_bottom), (0, 255, 0), thickness=-1)
        cv2.putText(
            overlay,
            text,
            (x1 + 4, text_bottom - baseline - 3),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 0, 0),
            1,
            cv2.LINE_AA,
        )
        gaze_x, gaze_y = [int(round(value)) for value in gaze_point.tolist()]
        cv2.circle(overlay, (gaze_x, gaze_y), 6, (0, 255, 255), thickness=-1, lineType=cv2.LINE_AA)
        cv2.circle(overlay, (gaze_x, gaze_y), 8, (0, 0, 0), thickness=1, lineType=cv2.LINE_AA)
    return overlay


def load_annotation_document(path: Path) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as handle:
        document = json.load(handle)
    if document.get("schema_version") != YOLO_BBOX_SCHEMA_VERSION:
        raise ValueError(f"Unsupported schema_version in {path}: {document.get('schema_version')}")
    if isinstance(document.get("frames"), list) is False:
        raise ValueError(f"Annotation document missing frames list: {path}")
    return document


def convert_video_path_to_parquet_path(video_path: Path, video_root_name: str, data_root_name: str) -> Path:
    parts = list(video_path.parts)
    if video_root_name not in parts:
        raise ValueError(f"Unable to infer parquet path from video path without '{video_root_name}': {video_path}")
    video_root_index = parts.index(video_root_name)
    parts[video_root_index] = data_root_name
    # Dataset videos are stored as session/videos/chunk/camera/episode.mp4 while parquet files
    # live under session/data/chunk/episode.parquet without the camera-key directory.
    if len(parts) >= video_root_index + 4:
        del parts[video_root_index + 2]
    return Path(*parts).with_suffix(".parquet")


def resolve_source_video_path(document: dict[str, Any], config: RuntimeConfig) -> Path:
    source = document.get("source", {})
    relative_video_path = source.get("relative_video_path")
    if isinstance(relative_video_path, str) and relative_video_path:
        dataset_root = resolve_path(config.input.dataset_root)
        assert dataset_root is not None
        return (dataset_root / relative_video_path).resolve()
    video_path = source.get("video_path")
    if isinstance(video_path, str) and video_path:
        return Path(video_path).expanduser().resolve()
    raise ValueError("Annotation document missing source.video_path and source.relative_video_path")


def resolve_parquet_path(document: dict[str, Any], config: RuntimeConfig) -> Path:
    source = document.get("source", {})
    relative_video_path = source.get("relative_video_path")
    if isinstance(relative_video_path, str) and relative_video_path:
        dataset_root = resolve_path(config.input.dataset_root)
        assert dataset_root is not None
        return (dataset_root / convert_video_path_to_parquet_path(Path(relative_video_path), config.input.video_root_name, config.input.data_root_name)).resolve()
    video_path = resolve_source_video_path(document, config)
    return convert_video_path_to_parquet_path(video_path, config.input.video_root_name, config.input.data_root_name).resolve()


def discover_annotation_jobs(config: RuntimeConfig) -> list[AnnotationJob]:
    input_root = resolve_path(config.input.input_root)
    assert input_root is not None
    annotation_root = input_root / config.input.annotation_dirname
    if annotation_root.is_dir() is False:
        raise FileNotFoundError(f"Annotation input directory does not exist: {annotation_root}")

    jobs: list[AnnotationJob] = []
    for annotation_path in sorted(annotation_root.rglob("*.bbox.json")):
        document = load_annotation_document(annotation_path)
        source_video_path = resolve_source_video_path(document, config)
        parquet_path = resolve_parquet_path(document, config)
        jobs.append(
            AnnotationJob(
                annotation_path=annotation_path,
                relative_annotation_path=annotation_path.relative_to(annotation_root),
                source_video_path=source_video_path,
                parquet_path=parquet_path,
            )
        )
    if config.input.max_videos is not None:
        jobs = jobs[: config.input.max_videos]
    return jobs


def build_output_paths(job: AnnotationJob, config: RuntimeConfig) -> JobOutputPaths:
    output_root = resolve_path(config.output.output_root)
    assert output_root is not None
    relative_parent = job.relative_annotation_path.parent
    overlay_stem = job.annotation_path.stem
    if overlay_stem.endswith(".bbox"):
        overlay_stem = overlay_stem[: -len(".bbox")]
    overlay_video_path = output_root / config.output.overlay_dirname / relative_parent / f"{overlay_stem}.mp4"
    annotation_path = output_root / config.output.annotation_dirname / job.relative_annotation_path
    return JobOutputPaths(annotation_path=annotation_path, overlay_video_path=overlay_video_path)


def should_skip_job(paths: JobOutputPaths, config: RuntimeConfig) -> bool:
    if config.output.overwrite:
        return False
    if config.output.write_overlay_video and paths.overlay_video_path.exists():
        return True
    if config.output.write_json and paths.annotation_path.exists():
        return True
    return False


def load_gripper_state_by_frame(parquet_path: Path, gripper_column: str) -> dict[int, float]:
    if parquet_path.is_file() is False:
        raise FileNotFoundError(f"Parquet file does not exist: {parquet_path}")
    df = pl.read_parquet(parquet_path, columns=["frame_index", gripper_column])
    if "frame_index" not in df.columns or gripper_column not in df.columns:
        raise ValueError(f"Parquet file missing required columns: {parquet_path}")
    state_by_frame: dict[int, float] = {}
    for frame_index, gripper_state in df.iter_rows():
        if gripper_state is None or math.isnan(float(gripper_state)):
            raise ValueError(f"Invalid gripper state at frame {frame_index} in {parquet_path}")
        state_by_frame[int(frame_index)] = float(gripper_state)
    return state_by_frame


def select_target_label(gripper_state: float, gate: GripperGateConfig) -> str:
    is_closed = gripper_state > gate.threshold if gate.closed_when == "high" else gripper_state <= gate.threshold
    return gate.closed_label if is_closed else gate.open_label


def filter_detections_for_frame(
    detections: list[dict[str, Any]],
    target_label: str,
    selection_policy: str,
) -> list[dict[str, Any]]:
    normalized_target = target_label.lower()
    candidates = [copy.deepcopy(det) for det in detections if str(det.get("label", "")).lower() == normalized_target]
    if not candidates:
        return []
    if selection_policy == "highest_score":
        candidates.sort(key=lambda det: float(det.get("score", float("-inf"))), reverse=True)
        candidates = candidates[:1]
    for instance_id, detection in enumerate(candidates, start=1):
        detection["instance_id"] = instance_id
    return candidates


def build_filtered_document(
    document: dict[str, Any],
    state_by_frame: dict[int, float],
    output_paths: JobOutputPaths,
    config: RuntimeConfig,
    parquet_path: Path,
) -> dict[str, Any]:
    output_root = resolve_path(config.output.output_root)
    assert output_root is not None

    filtered_document = copy.deepcopy(document)
    filtered_frames: list[dict[str, Any]] = []
    source_frames = document.get("frames", [])
    max_frames = config.input.max_frames
    for frame in source_frames[:max_frames]:
        source_frame_index = int(frame["source_frame_index"])
        if source_frame_index not in state_by_frame:
            raise ValueError(f"frame_index {source_frame_index} not found in parquet {parquet_path}")
        gripper_state = state_by_frame[source_frame_index]
        target_label = select_target_label(gripper_state, config.gripper_gate)
        filtered_detections = filter_detections_for_frame(
            frame.get("detections", []),
            target_label,
            config.gripper_gate.selection_policy,
        )
        filtered_frames.append(
            {
                "source_frame_index": source_frame_index,
                "timestamp_sec": float(frame.get("timestamp_sec", 0.0)),
                "num_instances": len(filtered_detections),
                "detections": filtered_detections,
            }
        )

    filtered_document["frames"] = filtered_frames
    processing = filtered_document.setdefault("processing", {})
    processing["processed_frame_count"] = len(filtered_frames)
    processing["is_partial"] = bool(processing.get("is_partial", False) or max_frames is not None)
    output = filtered_document.setdefault("output", {})
    output["annotation_path"] = (
        None
        if config.output.write_json is False
        else str(output_paths.annotation_path.relative_to(output_root))
    )
    output["overlay_video_path"] = (
        None
        if config.output.write_overlay_video is False
        else str(output_paths.overlay_video_path.relative_to(output_root))
    )
    filtered_document["postprocess"] = {
        "mode": POSTPROCESS_MODE,
        "gripper_column": config.gripper_gate.gripper_column,
        "threshold": float(config.gripper_gate.threshold),
        "closed_when": config.gripper_gate.closed_when,
        "closed_label": config.gripper_gate.closed_label,
        "open_label": config.gripper_gate.open_label,
        "selection_policy": config.gripper_gate.selection_policy,
        "source_parquet_path": str(parquet_path),
    }
    return filtered_document


def frame_to_arrays(frame: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, list[str], np.ndarray]:
    detections = frame.get("detections", [])
    if not detections:
        return (
            np.empty((0, 4), dtype=np.float32),
            np.empty((0,), dtype=np.float32),
            [],
            np.empty((0, 2), dtype=np.float32),
        )
    boxes_xyxy = np.asarray([det["bbox_xyxy"] for det in detections], dtype=np.float32)
    scores = np.asarray([float(det["score"]) for det in detections], dtype=np.float32)
    labels = [str(det["label"]) for det in detections]
    gaze_points_xy = np.asarray([det["gaze"] for det in detections], dtype=np.float32)
    return boxes_xyxy, scores, labels, gaze_points_xy


def render_overlay_video(document: dict[str, Any], source_video_path: Path, output_path: Path) -> None:
    source = document.get("source", {})
    fps = float(source.get("fps", 0.0))
    width = int(source.get("width", 0))
    height = int(source.get("height", 0))
    capture = cv2.VideoCapture(str(source_video_path))
    if capture.isOpened() is False:
        raise RuntimeError(f"Failed to open video: {source_video_path}")
    writer = create_video_writer(output_path, fps, width, height)
    current_source_frame_index = -1
    try:
        for frame_record in document.get("frames", []):
            target_frame_index = int(frame_record["source_frame_index"])
            while current_source_frame_index < target_frame_index:
                success, frame_bgr = capture.read()
                if success is False:
                    raise RuntimeError(
                        f"Video ended before reaching frame {target_frame_index}: {source_video_path}"
                    )
                current_source_frame_index += 1
            boxes_xyxy, scores, labels, gaze_points_xy = frame_to_arrays(frame_record)
            writer.write(draw_detections(frame_bgr, boxes_xyxy, scores, labels, gaze_points_xy))
    finally:
        capture.release()
        writer.release()


def process_job(job: AnnotationJob, config: RuntimeConfig) -> None:
    output_paths = build_output_paths(job, config)
    if should_skip_job(output_paths, config):
        print(f"[skip] Existing outputs found for {job.annotation_path}")
        return

    document = load_annotation_document(job.annotation_path)
    state_by_frame = load_gripper_state_by_frame(job.parquet_path, config.gripper_gate.gripper_column)
    filtered_document = build_filtered_document(document, state_by_frame, output_paths, config, job.parquet_path)

    if config.output.write_json:
        write_json_document(filtered_document, output_paths.annotation_path)
    if config.output.write_overlay_video:
        render_overlay_video(filtered_document, job.source_video_path, output_paths.overlay_video_path)
    tqdm.write(f"[done] {job.annotation_path} -> {output_paths.annotation_path}")


def run_pipeline(config: RuntimeConfig) -> None:
    jobs = discover_annotation_jobs(config)
    if not jobs:
        raise RuntimeError("No annotation jobs found in the requested input directory")

    errors: list[tuple[Path, str]] = []
    progress = tqdm(total=len(jobs), desc="episodes", unit="episode", dynamic_ncols=True)
    try:
        for job in jobs:
            try:
                process_job(job, config)
            except Exception as exc:  # noqa: BLE001
                if config.output.fail_fast:
                    raise
                errors.append((job.annotation_path, str(exc)))
                print(f"[error] {job.annotation_path}: {exc}")
            finally:
                progress.update(1)
    finally:
        progress.close()

    if errors:
        print(f"[summary] {len(errors)} job(s) failed")
        for path, error in errors:
            print(f"  - {path}: {error}")


def main() -> None:
    parser = build_arg_parser()
    args = parser.parse_args()
    os.chdir(REPO_ROOT)
    os.environ.update(configure_project_local_dirs())
    config = load_runtime_config(args.runtime_config)
    config = apply_overrides(config, args)
    run_pipeline(config)


if __name__ == "__main__":
    main()
