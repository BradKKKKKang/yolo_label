from pathlib import Path


CONFIG = {
    "input": {
        "input_root": str(Path("outputs") / "yolo11_video_astribot"),
        "annotation_dirname": "annotations_yolo11_bbox",
        "overlay_dirname": "videos_yolo11_overlay",
        "dataset_root": "/home/zihengkang/Datasets/shovel_popcorn",
        "video_root_name": "videos",
        "data_root_name": "data",
        "max_videos": None,
        "max_frames": None,
    },
    "output": {
        "output_root": str(Path("outputs") / "yolo11_video_astribot_gripper_gated"),
        "annotation_dirname": "annotations_yolo11_bbox",
        "overlay_dirname": "videos_yolo11_overlay",
        "write_overlay_video": True,
        "write_json": True,
        "overwrite": True,
        "fail_fast": False,
    },
    "gripper_gate": {
        "gripper_column": "poses_dict.astribot_gripper_right",
        "threshold": 40.0,
        "closed_when": "high",
        "closed_label": "white scoop",
        "open_label": "popcorn cup",
        "selection_policy": "highest_score",
    },
}
