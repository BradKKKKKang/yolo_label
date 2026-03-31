from pathlib import Path


CONFIG = {
    "model": {
        "weights_path": str(Path("weights") / "shovel_popcorn_20260331_01" / "best.pt"),
        "device": "cuda",
        "conf_threshold": 0.25,
        "iou_threshold": 0.45,
        "max_det": 20,
    },
    "input": {
        "mode": "dataset",  # dataset scans session subdirectories under dataset_root
        # Example single-video path; only used when mode == "single_video".
        "input_video": "/home/zihengkang/Datasets/shovel_popcorn/10201135_001/videos/chunk-000/images_dict.head.rgb/episode_000000.mp4",
        # Top-level dataset root containing session folders like 10201135_001 and 11021642_002.
        "dataset_root": "/home/zihengkang/Datasets/shovel_popcorn",
        "video_root_name": "videos",
        "camera_keys": ["images_dict.head.rgb"],
        "chunk_glob": "chunk-*",
        "episode_glob": "episode_*.mp4",
        "frame_stride": 1,
        "max_frames": None,
        "max_videos": None,
    },
    "output": {
        "output_root": str(Path("outputs") / "yolo11_video_astribot"),
        "overlay_dirname": "videos_yolo11_overlay",
        "annotation_dirname": "annotations_yolo11_bbox",
        "write_overlay_video": True,
        "write_json": True,
        "overwrite": True,
        "fail_fast": False,
        "log_interval": 30,
    },
    "prediction": {
        "target_labels": [],
    },
}
