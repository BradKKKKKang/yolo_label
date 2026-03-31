from __future__ import annotations

import csv
import sys
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Optional
from tqdm import tqdm

import cv2


@dataclass
class VideoRecord:
    dataset_name: str
    session_id: str
    relative_video_path: str
    absolute_video_path: Path
    episode_name: str


@dataclass
class FrameRecord:
    dataset_name: str
    session_id: str
    episode_name: str
    source_video_path: str
    relative_video_path: str
    frame_index: int
    timestamp_sec: float
    output_image_path: str


class Config:
    """
    所有可手动修改的配置统一放在这里。
    """

    def __init__(self) -> None:
        # ===== Input dataset =====
        self.dataset_root = Path("/home/zihengkang/Datasets")
        self.dataset_name = "shovel_popcorn"

        # 如果只想处理部分 session，可在这里填名单；否则设为 None
        self.session_whitelist: Optional[set[str]] = None
        # 例如：
        # self.session_whitelist = {"10170647_001", "10182344_002"}

        # 只处理这个子目录下的视频
        self.video_subdir = Path("videos/chunk-000/images_dict.head.rgb")
        self.episode_suffix = ".mp4"
        self.episode_prefix = "episode_"

        # ===== Output assets =====
        self.project_root = Path("/home/zihengkang/Code/yolo_popcorn_label")
        self.assets_root = self.project_root / "assets"
        self.output_dataset_root = self.assets_root / self.dataset_name
        self.manifest_dir = self.output_dataset_root / "_manifests"
        self.manifest_csv = self.manifest_dir / "frames_manifest.csv"

        # ===== Sampling =====
        self.sample_mode = "uniform_k"  # 目前只实现 uniform_k
        self.num_frames_per_video = 10
        self.min_frame_gap = 15  # 最小帧间隔，防止抽到太近的帧

        # 可选：跳过首尾，避免黑屏/切换帧
        self.trim_head_ratio = 1
        self.trim_tail_ratio = 1

        # ===== JPEG =====
        self.jpeg_quality = 95

        # ===== Runtime =====
        self.overwrite_existing_frames = False
        self.overwrite_manifest = True
        self.dry_run = False
        self.verbose = True

    @property
    def dataset_path(self) -> Path:
        return self.dataset_root / self.dataset_name


class DatasetPreparer:
    def __init__(self, cfg: Config) -> None:
        self.cfg = cfg
        self._progress_bar: Optional[tqdm] = None

    def run(self) -> None:
        self._validate_config()
        self._ensure_output_dirs()

        videos = self.scan_videos()
        if self.cfg.verbose:
            self._log(f"[INFO] Found {len(videos)} videos.")

        frame_records: List[FrameRecord] = []

        with tqdm(
            videos,
            desc="Extracting frames",
            unit="video",
            dynamic_ncols=True,
            file=sys.stdout,
        ) as progress:
            self._progress_bar = progress

            for video in progress:
                progress.set_postfix_str(f"{video.session_id}/{video.episode_name}")
                records = self.process_video(video)
                frame_records.extend(records)

        self._progress_bar = None

        self.write_manifest(frame_records)

    def _log(self, message: str) -> None:
        if self._progress_bar is not None:
            self._progress_bar.write(message)
            return
        print(message, flush=True)

    def _validate_config(self) -> None:
        if not self.cfg.dataset_path.exists():
            raise FileNotFoundError(
                f"Dataset path does not exist: {self.cfg.dataset_path}"
            )
        if self.cfg.num_frames_per_video <= 0:
            raise ValueError("num_frames_per_video must be > 0")
        if not (0.0 <= self.cfg.trim_head_ratio < 1.0):
            raise ValueError("trim_head_ratio must be in [0, 1)")
        if not (0.0 <= self.cfg.trim_tail_ratio < 1.0):
            raise ValueError("trim_tail_ratio must be in [0, 1)")
        if self.cfg.trim_head_ratio + self.cfg.trim_tail_ratio >= 1.0:
            raise ValueError("trim_head_ratio + trim_tail_ratio must be < 1.0")

    def _ensure_output_dirs(self) -> None:
        self.cfg.output_dataset_root.mkdir(parents=True, exist_ok=True)
        self.cfg.manifest_dir.mkdir(parents=True, exist_ok=True)

    def scan_videos(self) -> List[VideoRecord]:
        """
        扫描路径：
        {dataset_root}/{dataset_name}/{session_id}/videos/chunk-000/images_dict.head.rgb/episode_*.mp4
        """
        dataset_path = self.cfg.dataset_path
        records: List[VideoRecord] = []

        for session_dir in sorted(dataset_path.iterdir()):
            if not session_dir.is_dir():
                continue

            session_id = session_dir.name
            if self.cfg.session_whitelist is not None:
                if session_id not in self.cfg.session_whitelist:
                    continue

            video_dir = session_dir / self.cfg.video_subdir
            if not video_dir.exists():
                continue

            for video_path in sorted(video_dir.iterdir()):
                if not video_path.is_file():
                    continue
                if video_path.suffix.lower() != self.cfg.episode_suffix:
                    continue
                if not video_path.name.startswith(self.cfg.episode_prefix):
                    continue

                relative_video_path = video_path.relative_to(dataset_path)
                episode_name = video_path.stem

                records.append(
                    VideoRecord(
                        dataset_name=self.cfg.dataset_name,
                        session_id=session_id,
                        relative_video_path=str(relative_video_path),
                        absolute_video_path=video_path,
                        episode_name=episode_name,
                    )
                )

        return records

    def process_video(self, video: VideoRecord) -> List[FrameRecord]:
        cap = cv2.VideoCapture(str(video.absolute_video_path))
        if not cap.isOpened():
            raise RuntimeError(f"Failed to open video: {video.absolute_video_path}")

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        if fps <= 0:
            fps = 30.0

        frame_indices = self.sample_frame_indices(total_frames)
        if self.cfg.verbose:
            self._log(
                f"  [INFO] total_frames={total_frames}, fps={fps:.3f}, "
                f"sampled={len(frame_indices)}"
            )

        output_dir = self.build_output_episode_dir(video)
        if not self.cfg.dry_run:
            output_dir.mkdir(parents=True, exist_ok=True)

        records: List[FrameRecord] = []
        for frame_index in frame_indices:
            out_path = output_dir / f"frame_{frame_index:06d}.jpg"

            if out_path.exists() and not self.cfg.overwrite_existing_frames:
                timestamp_sec = frame_index / fps
                records.append(
                    FrameRecord(
                        dataset_name=video.dataset_name,
                        session_id=video.session_id,
                        episode_name=video.episode_name,
                        source_video_path=str(video.absolute_video_path),
                        relative_video_path=video.relative_video_path,
                        frame_index=frame_index,
                        timestamp_sec=timestamp_sec,
                        output_image_path=str(out_path),
                    )
                )
                continue

            ok = self.read_frame(cap, frame_index)
            if not ok:
                self._log(
                    f"  [WARN] Failed to read frame {frame_index} "
                    f"from {video.absolute_video_path}"
                )
                continue

            ret, frame = cap.read()
            if not ret or frame is None:
                self._log(
                    f"  [WARN] Empty frame {frame_index} "
                    f"from {video.absolute_video_path}"
                )
                continue

            if not self.cfg.dry_run:
                self.write_jpeg(out_path, frame)

            timestamp_sec = frame_index / fps
            records.append(
                FrameRecord(
                    dataset_name=video.dataset_name,
                    session_id=video.session_id,
                    episode_name=video.episode_name,
                    source_video_path=str(video.absolute_video_path),
                    relative_video_path=video.relative_video_path,
                    frame_index=frame_index,
                    timestamp_sec=timestamp_sec,
                    output_image_path=str(out_path),
                )
            )

        cap.release()
        return records

    def sample_frame_indices(self, total_frames: int) -> List[int]:
        if total_frames <= 0:
            return []

        if self.cfg.sample_mode != "uniform_k":
            raise NotImplementedError(
                f"Unsupported sample_mode: {self.cfg.sample_mode}"
            )

        start_idx = int(total_frames * self.cfg.trim_head_ratio)
        end_idx = int(total_frames * (1.0 - self.cfg.trim_tail_ratio)) - 1

        start_idx = max(0, start_idx)
        end_idx = min(total_frames - 1, end_idx)

        if end_idx < start_idx:
            return []

        valid_count = end_idx - start_idx + 1
        k = min(self.cfg.num_frames_per_video, valid_count)

        if k <= 0:
            return []

        if k == 1:
            return [(start_idx + end_idx) // 2]

        # 均匀采样
        raw_indices = []
        for i in range(k):
            pos = start_idx + round(i * (valid_count - 1) / (k - 1))
            raw_indices.append(int(pos))

        # 应用最小间隔约束
        filtered: List[int] = []
        for idx in raw_indices:
            if not filtered:
                filtered.append(idx)
                continue
            if idx - filtered[-1] >= self.cfg.min_frame_gap:
                filtered.append(idx)

        # 如果过滤后太少，补回一些不重复索引
        if len(filtered) < k:
            for idx in raw_indices:
                if idx not in filtered:
                    if not filtered or min(abs(idx - x) for x in filtered) >= self.cfg.min_frame_gap:
                        filtered.append(idx)
                if len(filtered) >= k:
                    break

        # 如果还是太少，就允许退化到去重后的 raw_indices
        if len(filtered) < k:
            filtered = sorted(set(raw_indices))

        return sorted(filtered)

    def build_output_episode_dir(self, video: VideoRecord) -> Path:
        """
        输出结构：
        assets/shovel_popcorn/{session_id}/videos/chunk-000/images_dict.head.rgb/{episode_name}/frame_xxxxxx.jpg
        """
        relative_video_path = Path(video.relative_video_path)
        relative_without_suffix = relative_video_path.with_suffix("")
        return self.cfg.output_dataset_root / relative_without_suffix

    @staticmethod
    def read_frame(cap: cv2.VideoCapture, frame_index: int) -> bool:
        return cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index)

    def write_jpeg(self, out_path: Path, frame) -> None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        ok = cv2.imwrite(
            str(out_path),
            frame,
            [int(cv2.IMWRITE_JPEG_QUALITY), self.cfg.jpeg_quality],
        )
        if not ok:
            raise RuntimeError(f"Failed to write image: {out_path}")

    def write_manifest(self, records: Iterable[FrameRecord]) -> None:
        if self.cfg.manifest_csv.exists() and self.cfg.overwrite_manifest:
            self.cfg.manifest_csv.unlink()

        fieldnames = [
            "dataset_name",
            "session_id",
            "episode_name",
            "source_video_path",
            "relative_video_path",
            "frame_index",
            "timestamp_sec",
            "output_image_path",
        ]

        with self.cfg.manifest_csv.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for r in records:
                writer.writerow(
                    {
                        "dataset_name": r.dataset_name,
                        "session_id": r.session_id,
                        "episode_name": r.episode_name,
                        "source_video_path": r.source_video_path,
                        "relative_video_path": r.relative_video_path,
                        "frame_index": r.frame_index,
                        "timestamp_sec": f"{r.timestamp_sec:.6f}",
                        "output_image_path": r.output_image_path,
                    }
                )


def main() -> None:
    cfg = Config()
    preparer = DatasetPreparer(cfg)
    preparer.run()


if __name__ == "__main__":
    main()