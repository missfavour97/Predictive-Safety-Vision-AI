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
FIGHT_THRESHOLD = 0.50
ALERT_AFTER_WINDOWS = 2
ALERT_COOLDOWN_SECONDS = 15
IMAGE_SIZE = (112, 112)
ALARM_SOUND = "/System/Library/Sounds/Basso.aiff"

device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

model = ViolenceClassifier().to(device)
model.load_state_dict(
    torch.load("checkpoints/fine_tuned_model.pth", map_location=device)
)
model.eval()

camera = cv2.VideoCapture(0)
if not camera.isOpened():
    raise RuntimeError(
        "Could not open the camera. Check VS Code camera permission in "
        "System Settings > Privacy & Security > Camera."
    )

frame_buffer = deque()
inference_queue = queue.Queue(maxsize=1)
stop_event = threading.Event()
result_lock = threading.Lock()

shared_result = {
    "fight_score": None,
    "alert_active": False,
}


def inference_worker():
    consecutive_high_scores = 0
    alert_latched = False
    last_alert_time = -ALERT_COOLDOWN_SECONDS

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

            if fight_score >= FIGHT_THRESHOLD:
                consecutive_high_scores += 1
            else:
                consecutive_high_scores = 0
                alert_latched = False

            alert_active = consecutive_high_scores >= ALERT_AFTER_WINDOWS
            cooldown_finished = (
                now - last_alert_time >= ALERT_COOLDOWN_SECONDS
            )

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

            # Keep only the newest pending clip if inference is behind.
            try:
                inference_queue.put_nowait(sampled_frames)
            except queue.Full:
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