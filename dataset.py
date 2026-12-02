from pathlib import Path
import hashlib

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset


VIDEO_EXTENSIONS = {".avi", ".mp4", ".mov", ".mkv"}
CLASS_LABELS = (("NonFight", 0), ("Fight", 1))
SUPPORTED_SPLITS = {"train", "val", "test"}


class ViolenceVideoDataset(Dataset):
    def __init__(
        self,
        split: str,
        root: str = "Dataset",
        frames_per_video: int = 16,
        image_size: tuple[int, int] = (112, 112),
        include_rlvs: bool = False,
    ):
        if split not in SUPPORTED_SPLITS:
            raise ValueError(
                f"split must be one of {sorted(SUPPORTED_SPLITS)}, got {split!r}"
            )

        self.root = Path(root) / split
        self.frames_per_video = frames_per_video
        self.image_size = image_size
        self.samples = []

        for class_name, label in CLASS_LABELS:
            class_dir = self.root / class_name
            if not class_dir.is_dir():
                raise FileNotFoundError(f"Folder not found: {class_dir}")

            videos = (
                path
                for path in class_dir.iterdir()
                if path.is_file() and path.suffix.lower() in VIDEO_EXTENSIONS
            )
            self.samples.extend(
                (video_path, label) for video_path in sorted(videos)
            )

        # RLVS has class folders but no train/validation/test split. Assign each
        # filename reproducibly to 80/10/10 so files are never moved or copied.
        if include_rlvs:
            rlvs_root = Path(root) / "Real Life Violence Dataset"
            if not rlvs_root.is_dir():
                raise FileNotFoundError(
                    f"RLVS folder not found: {rlvs_root}. Place it inside Dataset."
                )
            for class_name, label in (("NonViolence", 0), ("Violence", 1)):
                class_dir = rlvs_root / class_name
                if not class_dir.is_dir():
                    raise FileNotFoundError(f"Folder not found: {class_dir}")
                for video_path in sorted(class_dir.iterdir()):
                    if not video_path.is_file() or video_path.suffix.lower() not in VIDEO_EXTENSIONS:
                        continue
                    value = int(hashlib.sha256(video_path.name.encode()).hexdigest()[:8], 16) % 100
                    assigned_split = "train" if value < 80 else "val" if value < 90 else "test"
                    if assigned_split == split:
                        self.samples.append((video_path, label))

        if not self.samples:
            raise RuntimeError(f"No supported video files found under {self.root}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        video_path, label = self.samples[index]
        cap = cv2.VideoCapture(str(video_path))

        if not cap.isOpened():
            raise RuntimeError(f"Could not open video: {video_path}")

        try:
            frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            if frame_count <= 0:
                raise RuntimeError(f"Video has no readable frames: {video_path}")

            frame_indices = np.linspace(
                0, frame_count - 1, self.frames_per_video, dtype=int
            )

            frames = []
            for frame_index in frame_indices:
                cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_index))
                ok, frame = cap.read()

                if not ok:
                    raise RuntimeError(
                        f"Could not read frame {frame_index} from {video_path}"
                    )

                frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                frame = cv2.resize(frame, self.image_size)
                frame_tensor = (
                    torch.from_numpy(frame).permute(2, 0, 1).float() / 255
                )
                frames.append(frame_tensor)
        finally:
            cap.release()

        # Shape is [time, channels, height, width].
        return torch.stack(frames), torch.tensor(label, dtype=torch.long)
