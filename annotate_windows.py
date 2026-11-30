import argparse
import csv
import re
from pathlib import Path

import cv2


WINDOW_SECONDS = 2.0
LABEL_KEYS = {
    ord("f"): "Fight",
    ord("n"): "NonFight",
}


def safe_name(value):
    return re.sub(r"[^A-Za-z0-9._-]+", "_", value).strip("._") or "source"


def ensure_source_stays_in_one_split(manifest_path, source_id, split):
    if not manifest_path.exists():
        return

    with manifest_path.open(newline="", encoding="utf-8") as csv_file:
        for row in csv.DictReader(csv_file):
            if row["source_id"] == source_id and row["split"] != split:
                raise ValueError(
                    f"Source {source_id!r} is already in split "
                    f"{row['split']!r}; keep all windows from a source together."
                )


def save_window(video_path, start_frame, label, split, source_id, output_root):
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    writer = None
    output_path = None
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        if fps <= 1:
            fps = 30.0

        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        window_frames = max(1, round(fps * WINDOW_SECONDS))

        if start_frame < 0 or start_frame + window_frames > frame_count:
            raise ValueError(
                "There are not two full seconds remaining at this position. "
                "Seek earlier and try again."
            )

        manifest_path = output_root / "annotations.csv"
        ensure_source_stays_in_one_split(manifest_path, source_id, split)

        start_seconds = start_frame / fps
        label_dir = output_root / split / label
        label_dir.mkdir(parents=True, exist_ok=True)

        base_name = (
            f"{safe_name(source_id)}_{int(start_seconds * 1000):08d}_"
            f"{label.lower()}"
        )
        output_path = label_dir / f"{base_name}.mp4"
        suffix = 2
        while output_path.exists():
            output_path = label_dir / f"{base_name}_{suffix}.mp4"
            suffix += 1

        writer = cv2.VideoWriter(
            str(output_path),
            cv2.VideoWriter_fourcc(*"mp4v"),
            fps,
            (width, height),
        )
        if not writer.isOpened():
            raise RuntimeError(
                "Could not create the MP4 clip. Check that OpenCV has video "
                "writer support on this computer."
            )

        cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
        frames_written = 0
        for _ in range(window_frames):
            ok, frame = cap.read()
            if not ok:
                break
            writer.write(frame)
            frames_written += 1

        writer.release()
        writer = None

        if frames_written != window_frames:
            output_path.unlink(missing_ok=True)
            raise RuntimeError("The full two-second window could not be read.")

        output_root.mkdir(parents=True, exist_ok=True)
        write_header = not manifest_path.exists()
        with manifest_path.open("a", newline="", encoding="utf-8") as csv_file:
            fields = [
                "source_id",
                "source_path",
                "split",
                "label",
                "start_s",
                "end_s",
                "output_path",
            ]
            table = csv.DictWriter(csv_file, fieldnames=fields)
            if write_header:
                table.writeheader()
            table.writerow(
                {
                    "source_id": source_id,
                    "source_path": str(video_path),
                    "split": split,
                    "label": label,
                    "start_s": f"{start_seconds:.3f}",
                    "end_s": f"{start_seconds + WINDOW_SECONDS:.3f}",
                    "output_path": str(output_path.relative_to(output_root)),
                }
            )

        print(f"Saved {label} window: {output_path}")
    finally:
        if writer is not None:
            writer.release()
        cap.release()


def review_video(video_path, split, source_id, output_root):
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 1:
        fps = 30.0
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if frame_count <= 0:
        cap.release()
        raise RuntimeError(f"Video has no readable frames: {video_path}")

    current_frame = 0
    playing = False
    window_name = "Short-window annotator"

    print("Controls: Space play/pause | A/D seek 1 second | F Fight | N NonFight | Q quit")
    print("Pause at the start of a reviewed two-second window before labeling it.")

    try:
        while True:
            if playing:
                ok, frame = cap.read()
                if not ok:
                    playing = False
                    current_frame = frame_count - 1
                    cap.set(cv2.CAP_PROP_POS_FRAMES, current_frame)
                    ok, frame = cap.read()
            else:
                cap.set(cv2.CAP_PROP_POS_FRAMES, current_frame)
                ok, frame = cap.read()

            if not ok:
                break

            current_frame = max(
                0, int(cap.get(cv2.CAP_PROP_POS_FRAMES)) - 1
            )
            current_seconds = current_frame / fps

            display = frame.copy()
            cv2.putText(
                display,
                f"{current_seconds:.2f}s | {split} | source: {source_id}",
                (16, 28),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2,
            )
            cv2.putText(
                display,
                "Space play/pause | A/D seek | F Fight | N NonFight | Q quit",
                (16, 56),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 255, 0),
                1,
            )
            cv2.imshow(window_name, display)

            delay = max(1, round(1000 / fps)) if playing else 40
            key = cv2.waitKey(delay) & 0xFF

            if key in (ord("q"), 27):
                break
            if key == ord(" "):
                playing = not playing
            elif key in (ord("a"), ord("d")):
                playing = False
                direction = -1 if key == ord("a") else 1
                current_frame = min(
                    frame_count - 1,
                    max(0, current_frame + direction * round(fps)),
                )
            elif key in LABEL_KEYS:
                playing = False
                try:
                    save_window(
                        video_path=video_path,
                        start_frame=current_frame,
                        label=LABEL_KEYS[key],
                        split=split,
                        source_id=source_id,
                        output_root=output_root,
                    )
                except (RuntimeError, ValueError) as error:
                    print(f"Window not saved: {error}")
    finally:
        cap.release()
        cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser(
        description="Review a video and save labeled two-second windows."
    )
    parser.add_argument("video", help="Source video to review")
    parser.add_argument(
        "--split",
        choices=("train", "val", "test"),
        default="train",
        help="Dataset split for this source; keep a source in only one split.",
    )
    parser.add_argument(
        "--source-id",
        help="Shared ID for clips from the same original recording.",
    )
    parser.add_argument(
        "--output-root",
        default="Dataset/short_windows",
        help="Folder for extracted clips and annotations.csv.",
    )
    args = parser.parse_args()

    video_path = Path(args.video)
    if not video_path.is_file():
        parser.error(f"Video not found: {video_path}")

    source_id = args.source_id or video_path.stem
    review_video(
        video_path=video_path,
        split=args.split,
        source_id=source_id,
        output_root=Path(args.output_root),
    )


if __name__ == "__main__":
    main()
