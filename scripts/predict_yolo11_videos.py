from __future__ import annotations

import argparse
import importlib.util
import json
import os
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from typing import Any

import cv2
import numpy as np
from tqdm import tqdm


REPO_ROOT = Path(__file__).resolve().parents[1]
YOLO_BBOX_SCHEMA_VERSION = "yolo11_video_bbox/v2"
VALID_MODES = {"single_video", "dataset"}


@dataclass
class ModelConfig:
    weights_path: str
    device: str
    conf_threshold: float
    iou_threshold: float
    max_det: int


@dataclass
class InputConfig:
    mode: str
    input_video: str | None
    dataset_root: str | None
    video_root_name: str
    camera_keys: list[str]
    chunk_glob: str
    episode_glob: str
    frame_stride: int
    max_frames: int | None
    max_videos: int | None


@dataclass
class OutputConfig:
    output_root: str
    overlay_dirname: str
    annotation_dirname: str
    write_overlay_video: bool
    write_json: bool
    overwrite: bool
    fail_fast: bool
    log_interval: int


@dataclass
class PredictionConfig:
    target_labels: list[str]


@dataclass
class RuntimeConfig:
    model: ModelConfig
    input: InputConfig
    output: OutputConfig
    prediction: PredictionConfig


@dataclass
class VideoJob:
    source_video_path: Path
    relative_video_path: Path | None
    session_id: str | None
    chunk_id: str | None
    video_key: str | None
    episode_index: int | None


@dataclass
class VideoOutputPaths:
    overlay_video_path: Path
    annotation_path: Path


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
            model=ModelConfig(**raw_config["model"]),
            input=InputConfig(**raw_config["input"]),
            output=OutputConfig(**raw_config["output"]),
            prediction=PredictionConfig(**raw_config.get("prediction", {"target_labels": []})),
        )
    else:
        raise TypeError(f"Unsupported CONFIG type: {type(raw_config)}")
    return validate_runtime_config(config)


def _validate_probability(name: str, value: float) -> None:
    if not 0.0 <= value <= 1.0:
        raise ValueError(f"{name} must be within [0, 1], got {value}")


def _ensure_file_exists(name: str, path_value: str | None) -> None:
    if path_value is None:
        raise ValueError(f"{name} is required")
    path = resolve_path(path_value)
    assert path is not None
    if path.is_file() is False:
        raise FileNotFoundError(f"{name} does not exist: {path}")


def _ensure_directory_exists(name: str, path_value: str | None) -> None:
    if path_value is None:
        raise ValueError(f"{name} is required")
    path = resolve_path(path_value)
    assert path is not None
    if path.is_dir() is False:
        raise FileNotFoundError(f"{name} does not exist: {path}")


def _is_relative_to(path: Path, other: Path) -> bool:
    try:
        path.relative_to(other)
        return True
    except ValueError:
        return False


def discover_dataset_session_roots(dataset_root: Path, video_root_name: str) -> list[tuple[str, Path]]:
    direct_video_root = dataset_root / video_root_name
    if direct_video_root.is_dir():
        return [(dataset_root.name, dataset_root)]

    session_roots: list[tuple[str, Path]] = []
    for candidate in sorted(dataset_root.iterdir()):
        if candidate.is_dir() and (candidate / video_root_name).is_dir():
            session_roots.append((candidate.name, candidate))
    return session_roots


def validate_runtime_config(config: RuntimeConfig) -> RuntimeConfig:
    model = config.model
    inputs = config.input
    output = config.output
    prediction = config.prediction

    _ensure_file_exists("weights_path", model.weights_path)
    device = model.device.strip()
    if device == "":
        raise ValueError("model.device must not be empty")
    model.device = device
    _validate_probability("conf_threshold", model.conf_threshold)
    _validate_probability("iou_threshold", model.iou_threshold)
    if model.max_det <= 0:
        raise ValueError("max_det must be a positive integer")

    if inputs.mode not in VALID_MODES:
        raise ValueError(f"mode must be one of {sorted(VALID_MODES)}, got {inputs.mode}")
    if inputs.mode == "single_video":
        _ensure_file_exists("input_video", inputs.input_video)
    else:
        _ensure_directory_exists("dataset_root", inputs.dataset_root)
    if inputs.frame_stride < 1:
        raise ValueError("frame_stride must be a positive integer")
    if inputs.max_frames is not None and inputs.max_frames <= 0:
        raise ValueError("max_frames must be a positive integer when provided")
    if inputs.max_videos is not None and inputs.max_videos <= 0:
        raise ValueError("max_videos must be a positive integer when provided")
    inputs.video_root_name = inputs.video_root_name.strip() or "videos"
    normalized_camera_keys = [key.strip() for key in inputs.camera_keys if key.strip()]
    if inputs.mode == "dataset" and not normalized_camera_keys:
        raise ValueError("camera_keys must not be empty in dataset mode")
    inputs.camera_keys = normalized_camera_keys

    output.output_root = output.output_root.strip()
    if not output.output_root:
        raise ValueError("output_root must not be empty")
    if output.write_overlay_video is False and output.write_json is False:
        raise ValueError("At least one of write_overlay_video or write_json must be True")
    if output.log_interval <= 0:
        raise ValueError("log_interval must be a positive integer")

    output_root = resolve_path(output.output_root)
    assert output_root is not None
    if inputs.mode == "dataset":
        dataset_root = resolve_path(inputs.dataset_root)
        assert dataset_root is not None
        if _is_relative_to(output_root, dataset_root):
            raise ValueError(f"output_root must not be inside dataset_root: {dataset_root}")

    normalized_target_labels: list[str] = []
    seen_labels: set[str] = set()
    for label in prediction.target_labels:
        normalized = label.strip().lower()
        if normalized and normalized not in seen_labels:
            normalized_target_labels.append(normalized)
            seen_labels.add(normalized)
    prediction.target_labels = normalized_target_labels
    return config


def discover_video_jobs(config: RuntimeConfig) -> list[VideoJob]:
    inputs = config.input
    if inputs.mode == "single_video":
        video_path = resolve_path(inputs.input_video)
        assert video_path is not None
        return [
            VideoJob(
                source_video_path=video_path,
                relative_video_path=None,
                session_id=None,
                chunk_id=None,
                video_key=None,
                episode_index=None,
            )
        ]

    dataset_root = resolve_path(inputs.dataset_root)
    assert dataset_root is not None
    jobs: list[VideoJob] = []
    for session_id, session_root in discover_dataset_session_roots(dataset_root, inputs.video_root_name):
        video_root = session_root / inputs.video_root_name
        is_direct_session_root = session_root == dataset_root
        for camera_key in inputs.camera_keys:
            pattern = f"{inputs.chunk_glob}/{camera_key}/{inputs.episode_glob}"
            for video_path in sorted(video_root.glob(pattern)):
                if is_direct_session_root:
                    relative_video_path = Path(session_id) / video_path.relative_to(dataset_root)
                else:
                    relative_video_path = video_path.relative_to(dataset_root)
                relative_within_video_root = video_path.relative_to(video_root)
                chunk_id = relative_within_video_root.parts[0] if len(relative_within_video_root.parts) >= 1 else None
                video_key = relative_within_video_root.parts[1] if len(relative_within_video_root.parts) >= 2 else None
                jobs.append(
                    VideoJob(
                        source_video_path=video_path,
                        relative_video_path=relative_video_path,
                        session_id=session_id,
                        chunk_id=chunk_id,
                        video_key=video_key,
                        episode_index=_parse_episode_index(video_path.stem),
                    )
                )
    if inputs.max_videos is not None:
        jobs = jobs[:inputs.max_videos]
    return jobs


def _parse_episode_index(stem: str) -> int | None:
    if stem.startswith("episode_"):
        suffix = stem.split("_", 1)[1]
        if suffix.isdigit():
            return int(suffix)
    return None


def build_output_relative_parent(relative_video_path: Path, video_root_name: str) -> Path:
    parts = relative_video_path.parts
    if len(parts) >= 4 and parts[1] == video_root_name:
        return Path(parts[0], *parts[2:-1])
    return relative_video_path.parent


def build_output_paths(job: VideoJob, config: RuntimeConfig) -> VideoOutputPaths:
    output_root = resolve_path(config.output.output_root)
    assert output_root is not None
    if job.relative_video_path is None:
        stem = job.source_video_path.stem
        overlay_video_path = output_root / config.output.overlay_dirname / f"{stem}.mp4"
        annotation_path = output_root / config.output.annotation_dirname / f"{stem}.bbox.json"
    else:
        relative_parent = build_output_relative_parent(job.relative_video_path, config.input.video_root_name)
        overlay_video_path = output_root / config.output.overlay_dirname / relative_parent / job.source_video_path.name
        annotation_path = output_root / config.output.annotation_dirname / relative_parent / f"{job.source_video_path.stem}.bbox.json"
    return VideoOutputPaths(overlay_video_path=overlay_video_path, annotation_path=annotation_path)


def should_skip_job(paths: VideoOutputPaths, config: RuntimeConfig) -> bool:
    if config.output.overwrite:
        return False
    if config.output.write_overlay_video and paths.overlay_video_path.exists():
        return True
    if config.output.write_json and paths.annotation_path.exists():
        return True
    return False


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


def load_yolo_model(config: RuntimeConfig):
    from ultralytics import YOLO

    weights_path = resolve_path(config.model.weights_path)
    assert weights_path is not None
    model = YOLO(str(weights_path))
    return model


def normalize_model_names(model_names: Any) -> dict[int, str]:
    if isinstance(model_names, dict):
        return {int(index): str(name) for index, name in model_names.items()}
    if isinstance(model_names, list):
        return {index: str(name) for index, name in enumerate(model_names)}
    raise TypeError(f"Unsupported YOLO model names type: {type(model_names)}")


def validate_target_labels(config: RuntimeConfig, names_by_id: dict[int, str]) -> dict[str, str]:
    normalized = {name.lower(): name for name in names_by_id.values()}
    missing = [label for label in config.prediction.target_labels if label not in normalized]
    if missing:
        raise ValueError(f"target_labels not found in model classes: {missing}")
    return normalized


def create_episode_document(
    job: VideoJob,
    fps: float,
    frame_count: int,
    width: int,
    height: int,
    config: RuntimeConfig,
    output_paths: VideoOutputPaths,
) -> dict[str, Any]:
    output_root = resolve_path(config.output.output_root)
    weights_path = resolve_path(config.model.weights_path)
    assert output_root is not None
    assert weights_path is not None
    return {
        "schema_version": YOLO_BBOX_SCHEMA_VERSION,
        "source": {
            "video_path": str(job.source_video_path),
            "relative_video_path": None if job.relative_video_path is None else str(job.relative_video_path),
            "session_id": job.session_id,
            "chunk_id": job.chunk_id,
            "video_key": job.video_key,
            "episode_index": job.episode_index,
            "fps": float(fps),
            "frame_count": int(frame_count),
            "width": int(width),
            "height": int(height),
        },
        "model": {
            "weights_path": str(weights_path),
            "device": config.model.device,
            "conf_threshold": config.model.conf_threshold,
            "iou_threshold": config.model.iou_threshold,
            "max_det": config.model.max_det,
        },
        "prediction": {
            "target_labels": list(config.prediction.target_labels),
        },
        "processing": {
            "frame_stride": config.input.frame_stride,
            "max_frames": config.input.max_frames,
            "processed_frame_count": 0,
            "is_partial": config.input.frame_stride != 1 or config.input.max_frames is not None,
        },
        "output": {
            "overlay_video_path": None
            if config.output.write_overlay_video is False
            else str(output_paths.overlay_video_path.relative_to(output_root)),
            "annotation_path": None
            if config.output.write_json is False
            else str(output_paths.annotation_path.relative_to(output_root)),
        },
        "frames": [],
    }


def append_frame_record(
    document: dict[str, Any],
    frame_index: int,
    fps: float,
    boxes_xyxy: np.ndarray,
    scores: np.ndarray,
    labels: list[str],
    gaze_points_xy: np.ndarray,
) -> None:
    detections = []
    for instance_id, (box, label, score, gaze_point) in enumerate(zip(boxes_xyxy, labels, scores, gaze_points_xy), start=1):
        detections.append(
            {
                "instance_id": instance_id,
                "label": label,
                "score": float(score),
                "bbox_xyxy": [float(v) for v in box.tolist()],
                "gaze": [float(v) for v in gaze_point.tolist()],
            }
        )
    document["frames"].append(
        {
            "source_frame_index": frame_index,
            "timestamp_sec": float(frame_index / fps) if fps > 0 else 0.0,
            "num_instances": len(detections),
            "detections": detections,
        }
    )
    document["processing"]["processed_frame_count"] = len(document["frames"])


def predict_frame(model, frame_bgr: np.ndarray, config: RuntimeConfig, allowed_labels: set[str] | None, names_by_id: dict[int, str]):
    results = model.predict(
        source=frame_bgr,
        conf=config.model.conf_threshold,
        iou=config.model.iou_threshold,
        max_det=config.model.max_det,
        device=config.model.device,
        verbose=False,
    )
    result = results[0]
    if result.boxes is None or len(result.boxes) == 0:
        return np.empty((0, 4), dtype=np.float32), np.empty((0,), dtype=np.float32), []

    boxes = result.boxes.xyxy.detach().cpu().numpy().astype(np.float32)
    scores = result.boxes.conf.detach().cpu().numpy().astype(np.float32)
    class_ids = result.boxes.cls.detach().cpu().numpy().astype(np.int32)
    labels = [names_by_id[int(class_id)] for class_id in class_ids.tolist()]

    if allowed_labels is not None:
        keep_indices = [index for index, label in enumerate(labels) if label.lower() in allowed_labels]
        if keep_indices:
            boxes = boxes[keep_indices]
            scores = scores[keep_indices]
            labels = [labels[index] for index in keep_indices]
        else:
            boxes = np.empty((0, 4), dtype=np.float32)
            scores = np.empty((0,), dtype=np.float32)
            labels = []
    return boxes, scores, labels


def compute_bbox_centers(boxes_xyxy: np.ndarray) -> np.ndarray:
    if len(boxes_xyxy) == 0:
        return np.empty((0, 2), dtype=np.float32)
    return np.column_stack(
        (
            (boxes_xyxy[:, 0] + boxes_xyxy[:, 2]) / 2.0,
            (boxes_xyxy[:, 1] + boxes_xyxy[:, 3]) / 2.0,
        )
    ).astype(np.float32)


def compute_ref_point(width: int, height: int) -> np.ndarray:
    return np.array([width / 4.0, (3.0 * height) / 4.0], dtype=np.float32)


def postprocess_detections(
    boxes_xyxy: np.ndarray,
    scores: np.ndarray,
    labels: list[str],
    width: int,
    height: int,
) -> tuple[np.ndarray, np.ndarray, list[str], np.ndarray]:
    gaze_points_xy = compute_bbox_centers(boxes_xyxy)
    if len(labels) == 0:
        return boxes_xyxy, scores, labels, gaze_points_xy

    popcorn_indices = [index for index, label in enumerate(labels) if label.lower() == "popcorn cup"]
    if len(popcorn_indices) <= 1:
        return boxes_xyxy, scores, labels, gaze_points_xy

    ref_point = compute_ref_point(width, height)
    popcorn_gaze = gaze_points_xy[popcorn_indices]
    distances = np.linalg.norm(popcorn_gaze - ref_point, axis=1)
    nearest_popcorn_index = popcorn_indices[int(np.argmin(distances))]
    keep_indices = [
        index for index, label in enumerate(labels) if label.lower() != "popcorn cup" or index == nearest_popcorn_index
    ]
    return (
        boxes_xyxy[keep_indices],
        scores[keep_indices],
        [labels[index] for index in keep_indices],
        gaze_points_xy[keep_indices],
    )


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
    # Draw a white center cross on top of the black outline for visibility.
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


def process_video_job(job: VideoJob, model, names_by_id: dict[int, str], allowed_labels: set[str] | None, config: RuntimeConfig) -> None:
    output_paths = build_output_paths(job, config)
    if should_skip_job(output_paths, config):
        print(f"[skip] Existing outputs found for {job.source_video_path}")
        return

    capture = cv2.VideoCapture(str(job.source_video_path))
    if capture.isOpened() is False:
        raise RuntimeError(f"Failed to open video: {job.source_video_path}")

    fps = float(capture.get(cv2.CAP_PROP_FPS))
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    document = create_episode_document(job, fps, frame_count, width, height, config, output_paths)
    overlay_writer = create_video_writer(output_paths.overlay_video_path, fps, width, height) if config.output.write_overlay_video else None

    processed_frames = 0
    source_frame_index = 0
    progress_bar = tqdm(total=frame_count if frame_count > 0 else None, desc=job.source_video_path.name, unit="frame", dynamic_ncols=True)
    try:
        while True:
            success, frame_bgr = capture.read()
            if success is False:
                break
            if source_frame_index % config.input.frame_stride != 0:
                source_frame_index += 1
                progress_bar.update(1)
                continue
            if config.input.max_frames is not None and processed_frames >= config.input.max_frames:
                break

            boxes_xyxy, scores, labels = predict_frame(model, frame_bgr, config, allowed_labels, names_by_id)
            boxes_xyxy, scores, labels, gaze_points_xy = postprocess_detections(boxes_xyxy, scores, labels, width, height)
            if overlay_writer is not None:
                overlay_writer.write(draw_detections(frame_bgr, boxes_xyxy, scores, labels, gaze_points_xy))
            append_frame_record(document, source_frame_index, fps, boxes_xyxy, scores, labels, gaze_points_xy)

            processed_frames += 1
            progress_bar.update(1)
            source_frame_index += 1
    finally:
        progress_bar.close()
        capture.release()
        if overlay_writer is not None:
            overlay_writer.release()

    if config.output.write_json:
        write_json_document(document, output_paths.annotation_path)
    tqdm.write(f"[done] {job.source_video_path} -> {output_paths.annotation_path}")


def run_pipeline(config: RuntimeConfig) -> None:
    jobs = discover_video_jobs(config)
    if not jobs:
        raise RuntimeError("No videos found for the requested input configuration")

    model = load_yolo_model(config)
    names_by_id = normalize_model_names(model.names)
    normalized_names = validate_target_labels(config, names_by_id)
    allowed_labels = None if not config.prediction.target_labels else set(config.prediction.target_labels)
    if allowed_labels is not None:
        allowed_labels = {label for label in allowed_labels if label in normalized_names}

    errors: list[tuple[Path, str]] = []
    jobs_progress = tqdm(total=len(jobs), desc="videos", unit="video", dynamic_ncols=True) if config.input.mode == "dataset" else None
    try:
        for job in jobs:
            try:
                process_video_job(job, model, names_by_id, allowed_labels, config)
            except Exception as exc:  # noqa: BLE001
                if config.output.fail_fast:
                    raise
                errors.append((job.source_video_path, str(exc)))
                print(f"[error] {job.source_video_path}: {exc}")
            finally:
                if jobs_progress is not None:
                    jobs_progress.update(1)
    finally:
        if jobs_progress is not None:
            jobs_progress.close()
    if errors:
        print(f"[summary] {len(errors)} job(s) failed")
        for path, error in errors:
            print(f"  - {path}: {error}")


def apply_overrides(config: RuntimeConfig, args: argparse.Namespace) -> RuntimeConfig:
    if args.device is not None:
        config.model.device = args.device
    if args.input_video is not None:
        config.input.mode = "single_video"
        config.input.input_video = args.input_video
    if args.dataset_root is not None:
        config.input.mode = "dataset"
        config.input.dataset_root = args.dataset_root
    if args.camera_key is not None:
        config.input.camera_keys = [args.camera_key]
    if args.max_videos is not None:
        config.input.max_videos = args.max_videos
    if args.max_frames is not None:
        config.input.max_frames = args.max_frames
    return validate_runtime_config(config)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser("YOLO11 Astribot video bbox pipeline", add_help=True)
    parser.add_argument(
        "--runtime-config",
        type=str,
        default="runtime_configs/yolo11_video_astribot_default.py",
        help="Path to the runtime config Python file.",
    )
    parser.add_argument("--device", type=str, default=None, help="Override runtime config device.")
    parser.add_argument("--input-video", type=str, default=None, help="Override runtime config input video and switch to single_video mode.")
    parser.add_argument("--dataset-root", type=str, default=None, help="Override runtime config dataset root and switch to dataset mode.")
    parser.add_argument("--camera-key", type=str, default=None, help="Override runtime config camera key for dataset mode.")
    parser.add_argument("--max-videos", type=int, default=None, help="Limit number of videos processed.")
    parser.add_argument("--max-frames", type=int, default=None, help="Limit number of processed frames per video.")
    return parser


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
