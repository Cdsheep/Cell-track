from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas
from scipy.optimize import linear_sum_assignment


TRACK_COLUMNS = [
    "frame",
    "track_id",
    "detection_id",
    "centroid_y",
    "centroid_x",
    "area",
]

REQUIRED_DETECTION_COLUMNS = [
    "frame",
    "detection_id",
    "centroid_y",
    "centroid_x",
    "area",
]


@dataclass
class ActiveTrack:
    """State needed to link the next frame to an existing track."""

    track_id: int
    last_frame: int
    centroid_y: float
    centroid_x: float
    area: float
    velocity_y: float = 0.0
    velocity_x: float = 0.0
    state: np.ndarray | None = None
    covariance: np.ndarray | None = None


def _init_kalman_state(
    centroid_y: float,
    centroid_x: float,
    velocity_y: float,
    velocity_x: float,
) -> tuple[np.ndarray, np.ndarray]:
    state = np.array([centroid_y, centroid_x, velocity_y, velocity_x], dtype=float)
    covariance = np.diag([25.0, 25.0, 9.0, 9.0]).astype(float)
    return state, covariance


def _kalman_predict(
    state: np.ndarray,
    covariance: np.ndarray,
    dt: float,
    process_noise: float,
) -> tuple[np.ndarray, np.ndarray]:
    transition = np.array(
        [
            [1.0, 0.0, dt, 0.0],
            [0.0, 1.0, 0.0, dt],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=float,
    )
    process_covariance = np.eye(4, dtype=float) * float(process_noise)
    predicted_state = transition @ state
    predicted_covariance = transition @ covariance @ transition.T + process_covariance
    return predicted_state, predicted_covariance


def _kalman_update(
    state: np.ndarray,
    covariance: np.ndarray,
    measurement: np.ndarray,
    measurement_noise: float,
) -> tuple[np.ndarray, np.ndarray]:
    observation = np.array(
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
        ],
        dtype=float,
    )
    measurement_covariance = np.eye(2, dtype=float) * float(measurement_noise)
    innovation = measurement - observation @ state
    innovation_covariance = (
        observation @ covariance @ observation.T + measurement_covariance
    )
    kalman_gain = (
        covariance
        @ observation.T
        @ np.linalg.inv(innovation_covariance)
    )
    updated_state = state + kalman_gain @ innovation
    updated_covariance = (
        np.eye(4, dtype=float) - kalman_gain @ observation
    ) @ covariance
    return updated_state, updated_covariance


def _check_detection_columns(detections_df: pandas.DataFrame) -> None:
    missing_columns = [
        column
        for column in REQUIRED_DETECTION_COLUMNS
        if column not in detections_df.columns
    ]
    if missing_columns:
        raise ValueError(f"detections_df is missing columns: {missing_columns}")


def _row_to_track_point(row: pandas.Series, track_id: int) -> dict:
    return {
        "frame": int(row["frame"]),
        "track_id": int(track_id),
        "detection_id": int(row["detection_id"]),
        "centroid_y": float(row["centroid_y"]),
        "centroid_x": float(row["centroid_x"]),
        "area": float(row["area"]),
    }


def link_detections(
    detections_df: pandas.DataFrame,
    max_distance: float = 30.0,
    max_missing: int = 2,
    area_weight: float = 5.0,
    velocity_weight: float = 2.0,
    use_motion_prediction: bool = True,
    use_kalman: bool = True,
    kalman_process_noise: float = 1.0,
    kalman_measurement_noise: float = 4.0,
) -> pandas.DataFrame:
    """Link per-frame detections into tracks with Hungarian matching.

    Each active track is represented by its most recent centroid. For every new
    frame, detections are matched to active tracks by minimum total Euclidean
    distance. Matches farther than ``max_distance`` are rejected, and unmatched
    detections start new tracks.
    """
    if max_distance < 0:
        raise ValueError("max_distance must be non-negative.")
    if max_missing < 0:
        raise ValueError("max_missing must be non-negative.")
    if area_weight < 0:
        raise ValueError("area_weight must be non-negative.")
    if velocity_weight < 0:
        raise ValueError("velocity_weight must be non-negative.")
    if kalman_process_noise <= 0:
        raise ValueError("kalman_process_noise must be positive.")
    if kalman_measurement_noise <= 0:
        raise ValueError("kalman_measurement_noise must be positive.")

    _check_detection_columns(detections_df)

    if detections_df.empty:
        return pandas.DataFrame(columns=TRACK_COLUMNS)

    sorted_detections = detections_df.sort_values(
        ["frame", "detection_id"],
        kind="mergesort",
    )

    active_tracks: dict[int, ActiveTrack] = {}
    track_points: list[dict] = []
    next_track_id = 0

    for frame, frame_detections in sorted_detections.groupby("frame", sort=True):
        current_frame = int(frame)

        active_tracks = {
            track_id: track
            for track_id, track in active_tracks.items()
            if current_frame - track.last_frame - 1 <= max_missing
        }

        frame_detections = frame_detections.reset_index(drop=True)
        matched_detection_indices: set[int] = set()

        if active_tracks:
            track_ids = list(active_tracks.keys())
            predicted_states_by_track: dict[int, tuple[np.ndarray, np.ndarray]] = {}
            predicted_positions: list[list[float]] = []
            expected_velocities: list[list[float]] = []

            for track_id in track_ids:
                track = active_tracks[track_id]
                frame_gap = max(1, current_frame - track.last_frame)
                if use_kalman:
                    state = track.state
                    covariance = track.covariance
                    if state is None or covariance is None:
                        state, covariance = _init_kalman_state(
                            centroid_y=track.centroid_y,
                            centroid_x=track.centroid_x,
                            velocity_y=track.velocity_y,
                            velocity_x=track.velocity_x,
                        )
                    predicted_state, predicted_covariance = _kalman_predict(
                        state=state,
                        covariance=covariance,
                        dt=float(frame_gap),
                        process_noise=kalman_process_noise,
                    )
                    predicted_states_by_track[track_id] = (
                        predicted_state,
                        predicted_covariance,
                    )
                    predicted_positions.append(
                        [float(predicted_state[0]), float(predicted_state[1])]
                    )
                    expected_velocities.append(
                        [float(predicted_state[2]), float(predicted_state[3])]
                    )
                else:
                    predicted_y = track.centroid_y + (
                        track.velocity_y * frame_gap if use_motion_prediction else 0.0
                    )
                    predicted_x = track.centroid_x + (
                        track.velocity_x * frame_gap if use_motion_prediction else 0.0
                    )
                    predicted_positions.append([predicted_y, predicted_x])
                    expected_velocities.append([track.velocity_y, track.velocity_x])

            previous_positions = np.array(
                predicted_positions,
                dtype=float,
            )
            current_positions = frame_detections[["centroid_y", "centroid_x"]].to_numpy(
                dtype=float,
            )
            distance_matrix = np.linalg.norm(
                previous_positions[:, np.newaxis, :]
                - current_positions[np.newaxis, :, :],
                axis=2,
            )
            track_areas = np.array(
                [active_tracks[track_id].area for track_id in track_ids],
                dtype=float,
            )
            detection_areas = frame_detections["area"].to_numpy(dtype=float)
            area_ratio = np.maximum(
                track_areas[:, np.newaxis],
                detection_areas[np.newaxis, :],
            ) / np.maximum(
                np.minimum(
                    track_areas[:, np.newaxis],
                    detection_areas[np.newaxis, :],
                ),
                1.0,
            )
            area_penalty = np.log(area_ratio)
            observed_velocity = (
                current_positions[np.newaxis, :, :]
                - previous_positions[:, np.newaxis, :]
            )
            expected_velocity = np.array(expected_velocities, dtype=float)[:, np.newaxis, :]
            velocity_penalty = np.linalg.norm(
                observed_velocity - expected_velocity,
                axis=2,
            )
            cost_matrix = (
                distance_matrix
                + area_weight * area_penalty
                + velocity_weight * velocity_penalty
            )

            matched_track_rows, matched_detection_columns = linear_sum_assignment(
                cost_matrix
            )

            for track_row, detection_column in zip(
                matched_track_rows,
                matched_detection_columns,
            ):
                distance = distance_matrix[track_row, detection_column]
                if distance > max_distance:
                    continue

                track_id = track_ids[track_row]
                detection = frame_detections.iloc[detection_column]
                previous_track = active_tracks[track_id]
                new_centroid_y = float(detection["centroid_y"])
                new_centroid_x = float(detection["centroid_x"])
                frame_gap = max(1, current_frame - previous_track.last_frame)
                raw_velocity_y = (new_centroid_y - previous_track.centroid_y) / frame_gap
                raw_velocity_x = (new_centroid_x - previous_track.centroid_x) / frame_gap
                updated_state: np.ndarray | None = None
                updated_covariance: np.ndarray | None = None
                if use_kalman:
                    predicted_state, predicted_covariance = predicted_states_by_track[
                        track_id
                    ]
                    updated_state, updated_covariance = _kalman_update(
                        state=predicted_state,
                        covariance=predicted_covariance,
                        measurement=np.array([new_centroid_y, new_centroid_x], dtype=float),
                        measurement_noise=kalman_measurement_noise,
                    )
                    filtered_velocity_y = float(updated_state[2])
                    filtered_velocity_x = float(updated_state[3])
                else:
                    filtered_velocity_y = raw_velocity_y
                    filtered_velocity_x = raw_velocity_x
                track_points.append(_row_to_track_point(detection, track_id))
                active_tracks[track_id] = ActiveTrack(
                    track_id=track_id,
                    last_frame=current_frame,
                    centroid_y=new_centroid_y,
                    centroid_x=new_centroid_x,
                    area=float(detection["area"]),
                    velocity_y=filtered_velocity_y,
                    velocity_x=filtered_velocity_x,
                    state=updated_state,
                    covariance=updated_covariance,
                )
                matched_detection_indices.add(int(detection_column))

        for detection_index, detection in frame_detections.iterrows():
            if int(detection_index) in matched_detection_indices:
                continue

            track_id = next_track_id
            next_track_id += 1
            if use_kalman:
                initial_state, initial_covariance = _init_kalman_state(
                    centroid_y=float(detection["centroid_y"]),
                    centroid_x=float(detection["centroid_x"]),
                    velocity_y=0.0,
                    velocity_x=0.0,
                )
            else:
                initial_state = None
                initial_covariance = None
            track_points.append(_row_to_track_point(detection, track_id))
            active_tracks[track_id] = ActiveTrack(
                track_id=track_id,
                last_frame=current_frame,
                centroid_y=float(detection["centroid_y"]),
                centroid_x=float(detection["centroid_x"]),
                area=float(detection["area"]),
                state=initial_state,
                covariance=initial_covariance,
            )

    return pandas.DataFrame(track_points, columns=TRACK_COLUMNS)


def summarize_tracks(tracks_df: pandas.DataFrame) -> dict:
    """Return simple track-count and track-length statistics."""
    if tracks_df.empty:
        return {
            "num_tracks": 0,
            "num_track_points": 0,
            "mean_track_length": 0.0,
            "max_track_length": 0,
        }

    if "track_id" not in tracks_df.columns:
        raise ValueError("tracks_df is missing column: track_id")

    track_lengths = tracks_df.groupby("track_id").size()
    return {
        "num_tracks": int(track_lengths.shape[0]),
        "num_track_points": int(len(tracks_df)),
        "mean_track_length": float(track_lengths.mean()),
        "max_track_length": int(track_lengths.max()),
    }


def main() -> None:
    """Run a small self-contained test without reading any dataset files."""
    detections_df = pandas.DataFrame(
        [
            {
                "frame": 0,
                "detection_id": 1,
                "centroid_y": 10.0,
                "centroid_x": 10.0,
                "area": 50,
            },
            {
                "frame": 0,
                "detection_id": 2,
                "centroid_y": 80.0,
                "centroid_x": 80.0,
                "area": 70,
            },
            {
                "frame": 1,
                "detection_id": 1,
                "centroid_y": 12.0,
                "centroid_x": 11.0,
                "area": 52,
            },
            {
                "frame": 1,
                "detection_id": 2,
                "centroid_y": 79.0,
                "centroid_x": 82.0,
                "area": 68,
            },
            {
                "frame": 1,
                "detection_id": 3,
                "centroid_y": 150.0,
                "centroid_x": 150.0,
                "area": 40,
            },
            {
                "frame": 3,
                "detection_id": 1,
                "centroid_y": 15.0,
                "centroid_x": 13.0,
                "area": 55,
            },
            {
                "frame": 4,
                "detection_id": 1,
                "centroid_y": 152.0,
                "centroid_x": 149.0,
                "area": 42,
            },
        ]
    )

    tracks_df = link_detections(detections_df, max_distance=10.0, max_missing=2)
    print(tracks_df)
    print(summarize_tracks(tracks_df))


if __name__ == "__main__":
    main()
