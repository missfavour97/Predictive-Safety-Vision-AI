import argparse
from collections import deque
from pathlib import Path
import queue
import subprocess
import threading
import time
import cv2
import numpy as np
import torch
from model import ViolenceClassifier


FRAMES_PER_WINDOW = 16
WINDOW_SECONDS = 5
INFERENCE_INTERVAL = 1.0
IMAGE_SIZE = (112, 112)
ALARM_SOUND = "/System/Library/Sounds/Basso.aiff"


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run the Fight/NonFight detector on a webcam."
    )
    parser.add_argument(
        "--checkpoint", default="checkpoints/fine_tuned_model.pth"
    )
    parser.add_argument("--threshold", type=float, default=0.50)
    parser.add_argument("--cooldown", type=float, default=15.0)
    parser.add_argument("--alert-after-windows", type=int, default=2)
    parser.add_argument("--camera-index", type=int, default=0)
    return parser.parse_args()


def main():
    args = parse_args()
    if not 0 < args.threshold < 1:
        raise ValueError("threshold must be between 0 and 1.")
    if args.cooldown < 0 or args.alert_after_windows < 1:
        raise ValueError("cooldown cannot be negative and alert windows must be positive.")

    checkpoint = Path(args.checkpoint)
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint}")

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    model = ViolenceClassifier().to(device)
    model.load_state_dict(torch.load(checkpoint, map_location=device))
    model.eval()

    camera = cv2.VideoCapture(args.camera_index)
    if not camera.isOpened():
        raise RuntimeError(
            "Could not open the camera. Check VS Code camera permission in "
            "System Settings > Privacy & Security > Camera."
        )

    frame_buffer = deque()
    inference_queue = queue.Queue(maxsize=1)
    stop_event = threading.Event()
    result_lock = threading.Lock()
    shared_result = {"fight_score": None, "alert_active": False}

    def inference_worker():
        consecutive_high_scores = 0
        alert_latched = False
        last_alert_time = -args.cooldown

        while not stop_event.is_set():
            try:
                sampled_frames = inference_queue.get(timeout=0.1)
            except queue.Empty:
                continue

            try:
                video = (
                    torch.from_numpy(sampled_frames)
                    .permute(0, 3, 1, 2)
                    .float()
                    .div(255)
                    .unsqueeze(0)
                    .to(device)
                )

                with torch.no_grad():
                    scores = torch.softmax(model(video), dim=1)[0]
                    fight_score = scores[1].item()

                now = time.monotonic()
                if fight_score >= args.threshold:
                    consecutive_high_scores += 1
                else:
                    consecutive_high_scores = 0
                    alert_latched = False

                alert_active = (
                    consecutive_high_scores >= args.alert_after_windows
                )
                cooldown_finished = now - last_alert_time >= args.cooldown

                if alert_active and not alert_latched and cooldown_finished:
                    if Path(ALARM_SOUND).is_file():
                        subprocess.Popen(
                            [
                                "sh",
                                "-c",
                                'for i in 1 2 3; do afplay "$1"; done',
                                "alarm",
                                ALARM_SOUND,
                            ]
                        )
                    else:
                        print("\a", end="", flush=True)

                    print(
                        f"ALERT: possible violence "
                        f"(fight score {fight_score:.1%})"
                    )
                    last_alert_time = now
                    alert_latched = True

                with result_lock:
                    shared_result["fight_score"] = fight_score
                    shared_result["alert_active"] = alert_active

            except Exception as error:
                print(f"Inference error: {error}")
            finally:
                inference_queue.task_done()

    worker = threading.Thread(target=inference_worker, daemon=True)
    worker.start()

    last_submission_time = 0.0
    print("Camera monitor started. Press Q in the video window to quit.")

    try:
        while True:
            ok, frame = camera.read()
            if not ok:
                print("Could not read from the camera.")
                break

            now = time.monotonic()
            small = cv2.resize(frame, IMAGE_SIZE)
            small = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
            frame_buffer.append((now, small))

            while frame_buffer and now - frame_buffer[0][0] > WINDOW_SECONDS:
                frame_buffer.popleft()

            buffer_ready = (
                len(frame_buffer) >= FRAMES_PER_WINDOW
                and frame_buffer[-1][0] - frame_buffer[0][0]
                >= WINDOW_SECONDS * 0.8
            )

            if (
                buffer_ready
                and now - last_submission_time >= INFERENCE_INTERVAL
            ):
                indices = np.linspace(
                    0, len(frame_buffer) - 1, FRAMES_PER_WINDOW, dtype=int
                )
                sampled_frames = np.stack(
                    [frame_buffer[index][1] for index in indices]
                )

                try:
                    inference_queue.put_nowait(sampled_frames)
                except queue.Full:
                    # Drop stale work so the worker always gets a recent window.
                    try:
                        inference_queue.get_nowait()
                        inference_queue.task_done()
                    except queue.Empty:
                        pass
                    try:
                        inference_queue.put_nowait(sampled_frames)
                    except queue.Full:
                        pass

                last_submission_time = now

            with result_lock:
                fight_score = shared_result["fight_score"]
                alert_active = shared_result["alert_active"]

            if fight_score is None:
                status = "Building video window..."
                color = (0, 255, 0)
            elif alert_active:
                status = f"Possible violence ({fight_score:.1%})"
                color = (0, 0, 255)
            else:
                status = f"Fight score: {fight_score:.1%}"
                color = (0, 255, 0)

            cv2.putText(
                frame,
                status,
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                color,
                2,
            )
            cv2.imshow("Violence Monitor - press Q to quit", frame)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        stop_event.set()
        camera.release()
        cv2.destroyAllWindows()
        worker.join(timeout=2)


if __name__ == "__main__":
    main()
