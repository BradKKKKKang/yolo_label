from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Sequence


CANONICAL_CLASSES = ["popcorn cup", "white scoop"]
DEFAULT_ROOT = Path("/home/zihengkang/Code/yolo_popcorn_label/assets/shovel_popcorn")
FRAME_GLOB = "frame_*.jpg"


@dataclass
class EpisodeStatus:
    episode_dir: Path
    session_id: str
    episode_name: str
    image_count: int
    annotation_count: int
    is_complete: bool
    reasons: List[str]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Helper CLI for labelImg-based YOLO annotation workflow."
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    for command_name in ("scan", "next", "check"):
        subparser = subparsers.add_parser(command_name)
        subparser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
        subparser.add_argument("--session-id")
        subparser.add_argument("--episode-name")

    fix_empty_parser = subparsers.add_parser("fix-empty")
    fix_empty_parser.add_argument("--episode-dir", type=Path, required=True)

    return parser.parse_args()


def canonical_classes_path(root: Path) -> Path:
    return root / "predefined_classes.txt"


def ensure_canonical_classes_file(root: Path) -> Path:
    path = canonical_classes_path(root)
    path.parent.mkdir(parents=True, exist_ok=True)
    expected_text = "".join(f"{name}\n" for name in CANONICAL_CLASSES)
    if not path.exists() or path.read_text(encoding="utf-8") != expected_text:
        path.write_text(expected_text, encoding="utf-8")
    return path


def load_classes_file(path: Path) -> List[str]:
    lines = path.read_text(encoding="utf-8").splitlines()
    return [line.strip() for line in lines if line.strip()]


def iter_episode_dirs(
    root: Path,
    session_id: str | None = None,
    episode_name: str | None = None,
) -> List[Path]:
    episode_dirs = {frame_path.parent for frame_path in root.rglob(FRAME_GLOB)}
    ordered_dirs = sorted(episode_dirs)
    filtered_dirs: List[Path] = []

    for episode_dir in ordered_dirs:
        try:
            relative = episode_dir.relative_to(root)
        except ValueError:
            continue

        if not relative.parts:
            continue

        current_session_id = relative.parts[0]
        current_episode_name = episode_dir.name

        if session_id is not None and current_session_id != session_id:
            continue
        if episode_name is not None and current_episode_name != episode_name:
            continue

        filtered_dirs.append(episode_dir)

    return filtered_dirs


def validate_annotation_line(
    txt_path: Path,
    line_number: int,
    line: str,
) -> List[str]:
    reasons: List[str] = []
    tokens = line.split()

    if len(tokens) != 5:
        reasons.append(
            f"{txt_path.name}: line {line_number} must have 5 fields, got {len(tokens)}"
        )
        return reasons

    class_id_text, *coord_texts = tokens
    try:
        class_id = int(class_id_text)
    except ValueError:
        reasons.append(
            f"{txt_path.name}: line {line_number} class_id is not an integer"
        )
        return reasons

    if class_id not in (0, 1):
        reasons.append(
            f"{txt_path.name}: line {line_number} uses invalid class_id {class_id}"
        )

    coords: List[float] = []
    for coord_index, coord_text in enumerate(coord_texts, start=1):
        try:
            coord_value = float(coord_text)
        except ValueError:
            reasons.append(
                f"{txt_path.name}: line {line_number} field {coord_index + 1} is not a float"
            )
            return reasons
        coords.append(coord_value)

    x_center, y_center, width, height = coords
    if not (0.0 <= x_center <= 1.0):
        reasons.append(
            f"{txt_path.name}: line {line_number} x_center={x_center} outside [0, 1]"
        )
    if not (0.0 <= y_center <= 1.0):
        reasons.append(
            f"{txt_path.name}: line {line_number} y_center={y_center} outside [0, 1]"
        )
    if not (0.0 < width <= 1.0):
        reasons.append(
            f"{txt_path.name}: line {line_number} width={width} must be in (0, 1]"
        )
    if not (0.0 < height <= 1.0):
        reasons.append(
            f"{txt_path.name}: line {line_number} height={height} must be in (0, 1]"
        )

    return reasons


def summarize_missing(files: Sequence[Path], suffix: str) -> str:
    sample_names = ", ".join(path.name for path in files[:3])
    if len(files) > 3:
        sample_names += ", ..."
    return f"missing {len(files)} {suffix}: {sample_names}"


def collect_episode_status(episode_dir: Path, root: Path) -> EpisodeStatus:
    frame_paths = sorted(episode_dir.glob(FRAME_GLOB))
    txt_paths = sorted(episode_dir.glob("frame_*.txt"))

    relative = episode_dir.relative_to(root)
    session_id = relative.parts[0] if relative.parts else ""
    episode_name = episode_dir.name

    reasons: List[str] = []
    missing_txts: List[Path] = []

    for frame_path in frame_paths:
        txt_path = frame_path.with_suffix(".txt")
        if not txt_path.exists():
            missing_txts.append(txt_path)
            continue

        content = txt_path.read_text(encoding="utf-8").splitlines()
        non_empty_lines = [line.strip() for line in content if line.strip()]
        for line_number, line in enumerate(non_empty_lines, start=1):
            reasons.extend(validate_annotation_line(txt_path, line_number, line))

    if missing_txts:
        reasons.append(summarize_missing(missing_txts, ".txt files"))

    classes_path = episode_dir / "classes.txt"
    if classes_path.exists():
        classes = load_classes_file(classes_path)
        if classes != CANONICAL_CLASSES:
            reasons.append(
                f"classes.txt mismatch: expected {CANONICAL_CLASSES}, got {classes}"
            )

    return EpisodeStatus(
        episode_dir=episode_dir,
        session_id=session_id,
        episode_name=episode_name,
        image_count=len(frame_paths),
        annotation_count=len(txt_paths),
        is_complete=not reasons,
        reasons=reasons,
    )


def gather_statuses(
    root: Path,
    session_id: str | None,
    episode_name: str | None,
) -> List[EpisodeStatus]:
    episode_dirs = iter_episode_dirs(
        root, session_id=session_id, episode_name=episode_name
    )
    return [collect_episode_status(episode_dir, root) for episode_dir in episode_dirs]


def resolve_episode_dir(episode_dir: Path) -> Path:
    resolved_dir = episode_dir.resolve()
    if not resolved_dir.exists():
        raise ValueError(f"episode directory does not exist: {resolved_dir}")
    if not resolved_dir.is_dir():
        raise ValueError(f"episode path is not a directory: {resolved_dir}")
    return resolved_dir


def fix_empty_annotations(episode_dir: Path) -> int:
    frame_paths = sorted(episode_dir.glob(FRAME_GLOB))
    if not frame_paths:
        raise ValueError(f"no {FRAME_GLOB} files found in: {episode_dir}")

    created_paths: List[Path] = []
    existing_count = 0

    for frame_path in frame_paths:
        txt_path = frame_path.with_suffix(".txt")
        if txt_path.exists():
            existing_count += 1
            continue
        txt_path.write_text("", encoding="utf-8")
        created_paths.append(txt_path)

    print(f"episode_dir={episode_dir}")
    print(f"jpg_count={len(frame_paths)}")
    print(f"created_empty_txt={len(created_paths)}")
    print(f"existing_txt_skipped={existing_count}")

    if created_paths:
        preview_count = min(10, len(created_paths))
        print(f"created_files_preview={preview_count}/{len(created_paths)}")
        for path in created_paths[:preview_count]:
            print(path.name)

    return 0


def print_status(status: EpisodeStatus) -> None:
    state = "complete" if status.is_complete else "incomplete"
    print(f"[{state}] {status.episode_dir}")
    print(
        f"  session_id={status.session_id} episode_name={status.episode_name} "
        f"images={status.image_count} annotations={status.annotation_count}"
    )
    if status.reasons:
        print("  reasons:")
        for reason in status.reasons:
            print(f"    - {reason}")


def command_scan(statuses: Iterable[EpisodeStatus]) -> int:
    statuses = list(statuses)
    complete_count = sum(status.is_complete for status in statuses)
    incomplete_count = len(statuses) - complete_count

    print(
        f"episodes={len(statuses)} complete={complete_count} incomplete={incomplete_count}"
    )
    for status in statuses:
        state = "complete" if status.is_complete else "incomplete"
        print(
            f"{state}\t{status.episode_dir}\timages={status.image_count}\t"
            f"annotations={status.annotation_count}\treasons={len(status.reasons)}"
        )
    return 0


def command_next(statuses: Sequence[EpisodeStatus], classes_path: Path) -> int:
    for status in statuses:
        if status.is_complete:
            continue
        print_status(status)
        print(f'labelImg "{status.episode_dir}" "{classes_path}"')
        return 0

    print("No incomplete episode found.")
    return 0


def command_check(statuses: Iterable[EpisodeStatus]) -> int:
    statuses = list(statuses)
    for status in statuses:
        print_status(status)

    incomplete_count = sum(not status.is_complete for status in statuses)
    print(f"checked={len(statuses)} incomplete={incomplete_count}")
    return 1 if incomplete_count else 0


def main() -> int:
    args = parse_args()
    if args.command == "fix-empty":
        try:
            episode_dir = resolve_episode_dir(args.episode_dir)
            return fix_empty_annotations(episode_dir)
        except ValueError as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            return 1

    root = args.root.resolve()
    classes_path = ensure_canonical_classes_file(root)
    statuses = gather_statuses(
        root=root,
        session_id=args.session_id,
        episode_name=args.episode_name,
    )

    if args.command == "scan":
        return command_scan(statuses)
    if args.command == "next":
        return command_next(statuses, classes_path)
    if args.command == "check":
        return command_check(statuses)

    raise ValueError(f"Unsupported command: {args.command}")


if __name__ == "__main__":
    sys.exit(main())
