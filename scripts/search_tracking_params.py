from __future__ import annotations

import argparse
import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_loader import CellTrackingSequence, find_dataset_root
from src.dl_segmentation import load_unet_model, segment_frame_unet
from src.segmentation import detections_to_dataframe
from src.tracking import link_detections


DEFAULT_DATASET_NAME = "Fluo-N3DH-CHO"
DEFAULT_CHECKPOINT_PATH = Path("outputs") / "models" / "best_unet.pt"
DEFAULT_OUTPUT_PATH = Path("outputs") / "tracks" / "tracking_param_search.csv"


def parse_float_list(text: str) -> list[float]:
    return [float(part.strip()) for part in text.split(",") if part.strip()]


def parse_int_list(text: str) -> list[int]:
    return [int(part.strip()) for part in text.split(",") if part.strip()]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Grid-search tracking parameters on fixed DL detections.",
    )
    parser.add_argument("--sequence", default="01")
    parser.add_argument("--max-frames", type=int, default=30)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT_PATH)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--min-size", type=int, default=20)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--max-distance-grid", default="15,20,25")
    parser.add_argument("--max-missing-grid", default="1,2")
    parser.add_argument("--area-weight-grid", default="2,4,6")
    parser.add_argument("--velocity-weight-grid", default="0.5,1.0,1.5")
    parser.add_argument("--kalman-process-noise-grid", default="0.5,1.0,2.0")
    parser.add_argument("--kalman-measurement-noise-grid", default="2.0,4.0,8.0")
    parser.add_argument("--disable-kalman", action="store_true")
    parser.add_argument("--disable-motion-prediction", action="store_true")
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH)
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    if args.max_frames < 1:
        raise ValueError("--max-frames must be at least 1.")
    if args.top_k < 1:
        raise ValueError("--top-k must be at least 1.")
    if not 0 <= args.threshold <= 1:
        raise ValueError("--threshold must be in [0, 1].")
    if args.min_size < 1:
        raise ValueError("--min-size must be at least 1.")


def build_fixed_detections(args: argparse.Namespace) -> pd.DataFrame:
    dataset_root = find_dataset_root(DEFAULT_DATASET_NAME)
    sequence = CellTrackingSequence(dataset_root, sequence=args.sequence)
    if len(sequence) == 0:
        raise ValueError(f"No frames found for sequence {args.sequence!r}.")

    max_frames = min(args.max_frames, len(sequence))
    model, device = load_unet_model(args.checkpoint, device=args.device)

    all_detections: list[dict] = []
    for frame_number, (frame_index, image, _path) in enumerate(sequence):
        if frame_number >= max_frames:
            break
        frame_detections = segment_frame_unet(
            image=image,
            frame_index=frame_index,
            model=model,
            device=device,
            threshold=args.threshold,
            min_size=args.min_size,
        )
        all_detections.extend(frame_detections)

    detections_df = detections_to_dataframe(all_detections)
    if detections_df.empty:
        raise ValueError("No detections were produced; cannot search parameters.")
    return detections_df


def _track_smoothness_penalty(tracks_df: pd.DataFrame) -> float:
    penalty_values: list[float] = []
    for _, group in tracks_df.groupby("track_id", sort=False):
        g = group.sort_values("frame", kind="mergesort")
        if len(g) < 3:
            continue
        dy = np.diff(g["centroid_y"].to_numpy(dtype=float))
        dx = np.diff(g["centroid_x"].to_numpy(dtype=float))
        vy = np.diff(dy)
        vx = np.diff(dx)
        accel = np.sqrt(vy * vy + vx * vx)
        if accel.size:
            penalty_values.append(float(np.mean(accel)))
    if not penalty_values:
        return 0.0
    return float(np.mean(penalty_values))


def evaluate_tracks(tracks_df: pd.DataFrame) -> dict[str, float]:
    if tracks_df.empty:
        return {
            "num_tracks": 0.0,
            "num_track_points": 0.0,
            "mean_track_length": 0.0,
            "short_track_ratio": 1.0,
            "smoothness_penalty": 1e6,
            "score": -1e9,
        }

    lengths = tracks_df.groupby("track_id").size().to_numpy(dtype=float)
    num_tracks = float(lengths.size)
    mean_track_length = float(lengths.mean())
    short_track_ratio = float(np.mean(lengths <= 2))
    smoothness_penalty = _track_smoothness_penalty(tracks_df)
    num_track_points = float(len(tracks_df))

    score = (
        1.5 * mean_track_length
        - 2.0 * short_track_ratio
        - 0.3 * smoothness_penalty
        - 0.02 * num_tracks
    )
    return {
        "num_tracks": num_tracks,
        "num_track_points": num_track_points,
        "mean_track_length": mean_track_length,
        "short_track_ratio": short_track_ratio,
        "smoothness_penalty": smoothness_penalty,
        "score": score,
    }


def main() -> None:
    args = parse_args()
    validate_args(args)

    max_distance_grid = parse_float_list(args.max_distance_grid)
    max_missing_grid = parse_int_list(args.max_missing_grid)
    area_weight_grid = parse_float_list(args.area_weight_grid)
    velocity_weight_grid = parse_float_list(args.velocity_weight_grid)
    process_noise_grid = parse_float_list(args.kalman_process_noise_grid)
    measurement_noise_grid = parse_float_list(args.kalman_measurement_noise_grid)

    detections_df = build_fixed_detections(args)
    print(f"Fixed detections: {len(detections_df)} points")

    rows: list[dict[str, float | int | bool]] = []
    combinations = list(
        itertools.product(
            max_distance_grid,
            max_missing_grid,
            area_weight_grid,
            velocity_weight_grid,
            process_noise_grid,
            measurement_noise_grid,
        )
    )
    print(f"Parameter combinations: {len(combinations)}")

    for (
        max_distance,
        max_missing,
        area_weight,
        velocity_weight,
        process_noise,
        measurement_noise,
    ) in combinations:
        tracks_df = link_detections(
            detections_df=detections_df,
            max_distance=max_distance,
            max_missing=max_missing,
            area_weight=area_weight,
            velocity_weight=velocity_weight,
            use_motion_prediction=not args.disable_motion_prediction,
            use_kalman=not args.disable_kalman,
            kalman_process_noise=process_noise,
            kalman_measurement_noise=measurement_noise,
        )
        metrics = evaluate_tracks(tracks_df)
        row: dict[str, float | int | bool] = {
            "max_distance": max_distance,
            "max_missing": max_missing,
            "area_weight": area_weight,
            "velocity_weight": velocity_weight,
            "kalman_process_noise": process_noise,
            "kalman_measurement_noise": measurement_noise,
            "use_motion_prediction": not args.disable_motion_prediction,
            "use_kalman": not args.disable_kalman,
        }
        row.update(metrics)
        rows.append(row)

    results_df = pd.DataFrame(rows).sort_values("score", ascending=False).reset_index(
        drop=True
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    results_df.to_csv(args.output, index=False)

    print(f"Saved full ranking to: {args.output}")
    print("Top results:")
    print(results_df.head(args.top_k).to_string(index=False))


if __name__ == "__main__":
    main()

