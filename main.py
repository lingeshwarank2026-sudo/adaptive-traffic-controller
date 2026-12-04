"""
Adaptive four-road traffic signal simulation.
OpenCV + Ultralytics YOLOv8n, 2x2 video wall, demand-aware fair scheduler.

This is a simulation/prototype only; do not connect directly to real signal hardware.
"""
from __future__ import annotations

import argparse
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from ultralytics import YOLO

VEHICLE_CLASS_NAMES = {"car", "motorcycle", "bus", "truck"}
VEHICLE_COCO_IDS = {2, 3, 5, 7}  # COCO: car, motorcycle, bus, truck


@dataclass
class RoadState:
    name: str
    cap: cv2.VideoCapture
    fps: float
    frame: Optional[np.ndarray] = None
    count: int = 0
    demand: float = 0.0
    ended: bool = False
    last_frame_time: float = 0.0
    green_seconds_total: float = 0.0


class FairDemandScheduler:
    """Demand-aware scheduler with a strict round fairness barrier."""
    def __init__(self, min_green: float = 15.0, max_green: float = 45.0,
                 yellow: float = 3.0, demand_quantum: float = 3.0):
        if min_green < 15:
            raise ValueError("min_green must be at least 15 seconds.")
        if max_green < min_green:
            raise ValueError("max_green must be >= min_green.")
        self.min_green = min_green
        self.max_green = max_green
        self.yellow = yellow
        self.demand_quantum = demand_quantum
        self.current: Optional[int] = None
        self.phase = "STARTUP"
        self.phase_started = time.monotonic()
        self.phase_duration = 0.0
        self.served_in_round: set[int] = set()
        self.last_served: Optional[int] = None
        self.round_robin_cursor = 0
        self.manual_next: Optional[int] = None

    def request_manual(self, road_index: Optional[int]) -> None:
        self.manual_next = road_index

    def _eligible(self, n: int) -> list[int]:
        eligible = [i for i in range(n) if i not in self.served_in_round]
        if not eligible:
            self.served_in_round.clear()
            eligible = list(range(n))
        return eligible

    def choose_next(self, demands: list[float]) -> int:
        n = len(demands)
        eligible = self._eligible(n)
        if self.manual_next in eligible:
            chosen = int(self.manual_next)
            self.manual_next = None
            return chosen
        self.manual_next = None
        # Max demand first; cursor provides deterministic tie-breaking.
        ranked = sorted(eligible, key=lambda i: (-demands[i], (i - self.round_robin_cursor) % n))
        chosen = ranked[0]
        self.round_robin_cursor = (chosen + 1) % n
        return chosen

    def green_duration(self, demand: float) -> float:
        # Count-based adaptive extension, clamped to configured bounds.
        return min(self.max_green, self.min_green + max(0.0, demand) * self.demand_quantum)

    def start_next_green(self, demands: list[float], now: float) -> None:
        self.current = self.choose_next(demands)
        self.served_in_round.add(self.current)
        self.phase = "GREEN"
        self.phase_started = now
        self.phase_duration = self.green_duration(demands[self.current])

    def update(self, demands: list[float], now: float) -> None:
        if self.phase == "STARTUP":
            self.start_next_green(demands, now)
            return
        elapsed = now - self.phase_started
        if self.phase == "GREEN" and elapsed >= self.phase_duration:
            self.phase = "YELLOW"
            self.phase_started = now
            self.phase_duration = self.yellow
        elif self.phase == "YELLOW" and elapsed >= self.phase_duration:
            self.start_next_green(demands, now)

    def remaining(self, now: float) -> float:
        return max(0.0, self.phase_duration - (now - self.phase_started))


def resize_to_fit(frame: np.ndarray, width: int, height: int) -> np.ndarray:
    h, w = frame.shape[:2]
    if h <= 0 or w <= 0:
        return np.zeros((height, width, 3), dtype=np.uint8)
    scale = min(width / w, height / h)
    nw, nh = max(1, int(w * scale)), max(1, int(h * scale))
    resized = cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_AREA)
    canvas = np.zeros((height, width, 3), dtype=np.uint8)
    x, y = (width - nw) // 2, (height - nh) // 2
    canvas[y:y+nh, x:x+nw] = resized
    return canvas


def annotate_frame(frame: np.ndarray, result, road: RoadState, signal: str) -> np.ndarray:
    annotated = frame.copy()
    if result is not None and result.boxes is not None:
        names = result.names
        for box in result.boxes:
            cls_id = int(box.cls[0].item())
            if cls_id not in VEHICLE_COCO_IDS:
                continue
            conf = float(box.conf[0].item())
            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
            cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 220, 0), 2)
            label = f"{names.get(cls_id, str(cls_id))} {conf:.2f}"
            cv2.putText(annotated, label, (x1, max(18, y1 - 5)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 220, 0), 1, cv2.LINE_AA)
    color = (0, 200, 0) if signal == "GREEN" else (0, 220, 255) if signal == "YELLOW" else (0, 0, 255)
    cv2.rectangle(annotated, (8, 8), (min(annotated.shape[1]-8, 420), 92), (20, 20, 20), -1)
    cv2.putText(annotated, f"{road.name} | vehicles: {road.count}", (18, 34),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(annotated, f"Signal: {signal} | demand: {road.demand:.1f}", (18, 62),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2, cv2.LINE_AA)
    return annotated


def main() -> None:
    parser = argparse.ArgumentParser(description="Four-road adaptive traffic light simulation")
    parser.add_argument("--videos", nargs=4, default=None,
                        help="Four video paths in road order (default: road1.mp4 ... road4.mp4 next to this script)")
    parser.add_argument("--model", default="yolov8n.pt", help="Ultralytics model weights")
    parser.add_argument("--min-green", type=float, default=15.0)
    parser.add_argument("--max-green", type=float, default=45.0)
    parser.add_argument("--yellow", type=float, default=3.0)
    parser.add_argument("--display-width", type=int, default=1280)
    parser.add_argument("--display-height", type=int, default=720)
    parser.add_argument("--infer-every", type=int, default=2,
                        help="Run YOLO once per N decoded frames per road (default 2)")
    parser.add_argument("--conf", type=float, default=0.30)
    args = parser.parse_args()

    videos = args.videos or [str(Path(__file__).resolve().parent / f"road{i}.mp4") for i in (1, 2, 3, 4)]
    missing = [v for v in videos if not Path(v).exists()]
    if missing:
        parser.error("video file(s) not found: " + ", ".join(missing)
                     + "\nPass four paths explicitly, e.g. --videos a.mp4 b.mp4 c.mp4 d.mp4")

    model = YOLO(args.model)
    roads: list[RoadState] = []
    for i, video in enumerate(videos):
        path = Path(video)
        cap = cv2.VideoCapture(str(path))
        if not cap.isOpened():
            raise RuntimeError(f"Could not open video: {path}")
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        if not np.isfinite(fps) or fps <= 0.1:
            fps = 25.0
        roads.append(RoadState(name=f"Road {i+1}", cap=cap, fps=fps))

    scheduler = FairDemandScheduler(args.min_green, args.max_green, args.yellow)
    cell_w, cell_h = args.display_width // 2, args.display_height // 2
    frame_index = [0] * 4
    last_results = [None] * 4
    last_detection_wall = [0.0] * 4
    wall_start = time.monotonic()
    next_frame_due = [wall_start] * 4

    print("Simulation started. Press q/Esc to quit; keys 1-4 request a road for the next eligible phase; a=auto.")
    try:
        while True:
            now = time.monotonic()
            for i, road in enumerate(roads):
                # Independent per-stream pacing: videos with different FPS advance independently.
                if now >= next_frame_due[i] and not road.ended:
                    ok, frame = road.cap.read()
                    if not ok:
                        # Loop prerecorded video for a continuous demo; set ended=True instead if desired.
                        road.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                        ok, frame = road.cap.read()
                    if ok:
                        road.frame = frame
                        frame_index[i] += 1
                        next_frame_due[i] = now + (1.0 / road.fps)
                        if frame_index[i] % max(1, args.infer_every) == 0 or last_results[i] is None:
                            result = model.predict(frame, verbose=False, conf=args.conf, classes=sorted(VEHICLE_COCO_IDS))[0]
                            last_results[i] = result
                            road.count = len(result.boxes) if result.boxes is not None else 0
                            # Demand combines the current count with a modest persistence term.
                            road.demand = float(road.count)
                            last_detection_wall[i] = now

            demands = [r.demand for r in roads]
            scheduler.update(demands, now)
            for i, road in enumerate(roads):
                signal = "RED"
                if scheduler.current == i:
                    signal = scheduler.phase
                if road.frame is None:
                    display = np.zeros((cell_h, cell_w, 3), dtype=np.uint8)
                    cv2.putText(display, f"{road.name}: waiting for frame", (20, 40),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)
                else:
                    display = annotate_frame(road.frame, last_results[i], road, signal)
                    display = resize_to_fit(display, cell_w, cell_h)
                if signal == "GREEN":
                    status_color = (0, 200, 0)
                elif signal == "YELLOW":
                    status_color = (0, 220, 255)
                else:
                    status_color = (0, 0, 255)
                cv2.circle(display, (cell_w - 28, 28), 12, status_color, -1)
                canvas_y = 0 if i < 2 else cell_h
                canvas_x = 0 if i % 2 == 0 else cell_w
                if i == 0:
                    grid = np.zeros((cell_h * 2, cell_w * 2, 3), dtype=np.uint8)
                grid[canvas_y:canvas_y+cell_h, canvas_x:canvas_x+cell_w] = display

            # Controller status strip
            status_h = 54
            status = np.zeros((status_h, grid.shape[1], 3), dtype=np.uint8)
            phase = scheduler.phase
            current_name = roads[scheduler.current].name if scheduler.current is not None else "None"
            cv2.putText(status, f"PHASE: {phase} | CURRENT: {current_name} | remaining: {scheduler.remaining(now):.1f}s",
                        (12, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255,255,255), 2, cv2.LINE_AA)
            served = ",".join(str(x+1) for x in sorted(scheduler.served_in_round)) or "-"
            cv2.putText(status, f"Served this fairness round: {served} | min green: {args.min_green:.0f}s",
                        (12, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180,220,255), 1, cv2.LINE_AA)
            output = np.vstack([grid, status])
            cv2.imshow("Adaptive Smart Traffic Controller - 4 Roads", output)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            elif key in (ord("1"), ord("2"), ord("3"), ord("4")):
                scheduler.request_manual(int(chr(key)) - 1)
            elif key == ord("a"):
                scheduler.request_manual(None)

    finally:
        for road in roads:
            road.cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
