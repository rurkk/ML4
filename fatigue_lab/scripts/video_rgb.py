"""Extract and optionally score one-minute RGB windows from a local video."""
import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import pandas as pd
from scipy.signal import savgol_filter

from rgb_data import CHANNELS, TIME

SAMPLE_RATE = 1
SMOOTH_WINDOW = 7
MAX_FACE_GAP = 3
WINDOW_SECONDS = len(TIME)
CASCADES = ('frontalface_default', 'frontalface_alt', 'profileface')


def face_mean(frame, detectors):
    height, width = frame.shape[:2]
    scale = min(1.0, 640 / max(height, width))
    small = cv.resize(frame, None, fx=scale, fy=scale, interpolation=cv.INTER_AREA)
    gray = cv.equalizeHist(cv.cvtColor(small, cv.COLOR_BGR2GRAY))
    for name, detector in detectors:
        faces = detector.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(28, 28))
        if len(faces):
            break
    else:
        return np.full(len(CHANNELS), np.nan), ''
    x, y, w, h = max(faces, key=lambda face: face[2] * face[3])
    left, top = int((x + w * .15) / scale), int((y + h * .15) / scale)
    right, bottom = int((x + w * .85) / scale), int((y + h * .85) / scale)
    roi = frame[top:bottom, left:right]
    return np.asarray(cv.mean(roi)[:3][::-1]), name


def sample_video(path):
    cap = cv.VideoCapture(str(path), cv.CAP_FFMPEG)
    try:
        if not cap.isOpened():
            raise ValueError(f'Cannot open video: {path}')
        fps = cap.get(cv.CAP_PROP_FPS)
        if not np.isfinite(fps) or fps < SAMPLE_RATE:
            raise ValueError(f'Expected a video at {SAMPLE_RATE} fps or higher')
        detectors = [
            (name, cv.CascadeClassifier(cv.data.haarcascades + f'haarcascade_{name}.xml'))
            for name in CASCADES
        ]
        if any(detector.empty() for _, detector in detectors):
            raise RuntimeError('An OpenCV face cascade failed to load')

        rows = []
        frame_index = 0
        second = 0
        first_pts = 0.0
        last_t = 0.0
        use_pts = False
        while cap.grab():
            pts = cap.get(cv.CAP_PROP_POS_MSEC) / 1000
            if frame_index == 0:
                first_pts = pts
            elif frame_index == 1:
                use_pts = bool(np.isfinite(pts - first_pts) and pts > first_pts)
            t = pts - first_pts if use_pts else frame_index / fps
            if not np.isfinite(t) or t + 1e-6 < last_t:
                raise ValueError(f'Invalid video timestamp at frame {frame_index}')
            last_t = t

            while second <= t + 1e-6:
                mean = np.full(len(CHANNELS), np.nan)
                source_t = np.nan
                detector_name = ''
                if t - second <= .5:
                    ok, frame = cap.retrieve()
                    if not ok:
                        raise ValueError(f'Cannot decode frame {frame_index}')
                    mean, detector_name = face_mean(frame, detectors)
                    source_t = t
                rows.append([second, source_t, detector_name, *mean])
                second += 1
            frame_index += 1
        if not rows:
            raise ValueError('The video contains no decodable frames')
    finally:
        cap.release()

    columns = ['second', 'frame_time_s', 'detector', *CHANNELS]
    return pd.DataFrame(rows, columns=columns), {
        'video': Path(path).name, 'source_fps': fps, 'source_frames': frame_index,
        'duration_s': last_t + 1 / fps, 'clock': 'presentation_timestamps' if use_pts else 'nominal_fps',
        'signal_hz': SAMPLE_RATE,
    }


def smooth_signals(raw):
    values = raw.copy()
    valid = np.isfinite(values).all(axis=1)
    indices = np.flatnonzero(valid)
    for left, right in zip(indices[:-1], indices[1:]):
        if 1 < right - left <= MAX_FACE_GAP + 1:
            frac = np.arange(1, right - left)[:, None] / (right - left)
            values[left + 1:right] = (1 - frac) * values[left] + frac * values[right]
    available = np.flatnonzero(np.isfinite(values).all(axis=1))
    for segment in np.split(available, np.flatnonzero(np.diff(available) > 1) + 1):
        window = min(SMOOTH_WINDOW, len(segment))
        if window % 2 == 0:
            window -= 1
        if window >= 3:
            values[segment] = savgol_filter(values[segment], window, polyorder=2, axis=0)
    return values


def align_labels(path, total_minutes):
    if path is None:
        return pd.Series(dtype=float)
    labels = pd.read_csv(path)
    if set(labels.columns) != {'minute', 'AU'}:
        raise ValueError('Labels must contain exactly the columns minute,AU')
    minutes = pd.to_numeric(labels['minute'], errors='raise')
    target = pd.to_numeric(labels['AU'], errors='raise')
    if (not np.isfinite(minutes).all() or not (minutes % 1 == 0).all() or
            not minutes.is_unique or not minutes.between(0, total_minutes - 1).all() or
            np.isinf(target).any()):
        raise ValueError('Labels require unique zero-based full minutes and finite or empty AU values')
    return pd.Series(target.to_numpy(), index=minutes.astype(int))


def extract_video(video, output, labels=None):
    output = Path(output)
    samples, summary = sample_video(video)
    raw = samples[list(CHANNELS)].to_numpy()
    smooth = smooth_signals(raw)
    samples['face_detected'] = np.isfinite(raw).all(axis=1)
    samples['interpolated'] = ~samples.face_detected & np.isfinite(smooth).all(axis=1)
    for i, channel in enumerate(CHANNELS):
        samples[f'{channel}_smooth'] = smooth[:, i]

    n_minutes = min(len(samples) // WINDOW_SECONDS, int((summary['duration_s'] + .001) // WINDOW_SECONDS))
    label_values = align_labels(labels, n_minutes)
    windows = []
    for minute in range(n_minutes):
        start = minute * WINDOW_SECONDS
        rows = samples.iloc[start:start + WINDOW_SECONDS]
        rgb = smooth[start:start + WINDOW_SECONDS]
        record = {
            'minute': minute, 'AU': label_values.get(minute, np.nan),
            'face_detected_seconds': int(rows.face_detected.sum()),
            'interpolated_seconds': int(rows.interpolated.sum()),
            'usable': bool(np.isfinite(rgb).all()),
        }
        for i, channel in enumerate(CHANNELS):
            record.update({f'{channel}_{k}': value for k, value in zip(TIME, rgb[:, i])})
        windows.append(record)
    signal_columns = [f'{channel}_{k}' for channel in CHANNELS for k in TIME]
    windows = pd.DataFrame(
        windows, columns=['minute', 'AU', 'face_detected_seconds', 'interpolated_seconds', 'usable',
                          *signal_columns],
    )
    summary.update({
        'seconds_sampled': len(samples), 'seconds_with_face': int(samples.face_detected.sum()),
        'face_by_detector': {k: int(v) for k, v in samples.detector.value_counts().items() if k},
        'seconds_interpolated': int(samples.interpolated.sum()), 'full_minutes': n_minutes,
        'usable_minutes': int(windows.usable.sum()), 'labeled_minutes': int(windows.AU.notna().sum()),
        'trailing_samples': len(samples) - n_minutes * WINDOW_SECONDS,
        'max_interpolated_gap_s': MAX_FACE_GAP, 'max_savgol_window_s': SMOOTH_WINDOW,
    })
    output.mkdir(parents=True, exist_ok=True)
    samples.to_csv(output / 'samples.csv', index=False)
    windows.to_csv(output / 'windows.csv', index=False)
    (output / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    return summary, windows


def predict_windows(windows, model_path):
    import joblib
    from rgb_models import model_input

    bundle = joblib.load(model_path)
    keep = windows.loc[windows.usable]
    result = windows[['minute', 'AU', 'usable']].copy()
    result['predicted_AU'] = np.nan
    if len(keep):
        signals = np.stack([
            keep[[f'{channel}_{k}' for k in TIME]].to_numpy() for channel in CHANNELS
        ], axis=1)
        channels = bundle['channels']
        x = model_input(signals, bundle['name'], channels)
        result.loc[keep.index, 'predicted_AU'] = bundle['model'].predict(x)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('video', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--labels', type=Path, help='CSV with minute,AU, minutes numbered from zero')
    parser.add_argument('--model', type=Path, help='Optional fitted_model.joblib from this laboratory')
    args = parser.parse_args()
    summary, windows = extract_video(args.video, args.output, args.labels)
    if args.model is not None:
        predict_windows(windows, args.model).to_csv(args.output / 'predictions.csv', index=False)
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
