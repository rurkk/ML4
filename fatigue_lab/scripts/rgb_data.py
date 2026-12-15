"""Loading, joining and describing the minute-level RGB data."""
import hashlib
import json
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import detrend, welch

CHANNELS = 'RGB'
CHANNEL_SETS = tuple(''.join(group) for n in (1, 2, 3) for group in combinations(CHANNELS, n))
TIME = [f't{i}' for i in range(60)]
KEY = ['subject', 'file']


def read_dataset(root):
    root = Path(root)
    manifest = json.loads((root / 'data/source_metadata.json').read_text())
    channels = {channel: [] for channel in CHANNELS}
    for entry in manifest['files']:
        path = root / entry['path']
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() != entry['sha256']:
            raise ValueError(f'Checksum mismatch: {path}')
        frame = pd.read_csv(path, dtype={'file': 'string'})
        if list(frame.columns) != TIME + ['file', 'AU']:
            raise ValueError(f'Unexpected CSV columns: {path}')
        subject = int(path.stem.rsplit('_', 1)[1])
        channels[path.parent.name].append(frame.assign(subject=subject))

    joined = {c: pd.concat(parts).set_index(KEY).sort_index() for c, parts in channels.items()}
    for c, frame in joined.items():
        if not frame.index.is_unique or not frame.index.equals(joined['R'].index):
            raise ValueError(f'Unmatched or duplicated minute identifiers in {c}')
        if not frame['AU'].equals(joined['R']['AU']):
            raise ValueError(f'Inconsistent AU labels in {c}')

    meta = joined['R'][['AU']].reset_index()
    minute = meta['file'].str.extract(r'^(.+)_min([0-9]+)$')
    if minute.isna().any().any():
        raise ValueError('Cannot parse the recording name and minute')
    meta['recording'] = minute[0]
    meta['minute'] = minute[1].astype(int)
    signals = np.stack([joined[c][TIME].to_numpy(dtype=np.float64) for c in CHANNELS], axis=1)
    if not np.isfinite(signals).all() or np.isinf(meta['AU']).any():
        raise ValueError('Non-finite RGB values or infinite AU values')
    if np.unique(signals.reshape(len(signals), -1), axis=0).shape[0] != len(signals):
        raise ValueError('Duplicated RGB windows require an explicit policy before splitting')
    return meta, signals


def channel_features(signal):
    """Statistical, time-domain and frequency-domain features at 1 Hz."""
    q10, median, q90 = np.quantile(signal, [.1, .5, .9], axis=1)
    change = np.diff(signal, axis=1)
    trend = np.arange(signal.shape[1], dtype=float)
    trend -= trend.mean()
    stationary = detrend(signal, axis=1)
    numerator = np.sum(stationary[:, :-1] * stationary[:, 1:], axis=1)
    denominator = np.sqrt(
        np.sum(stationary[:, :-1] ** 2, axis=1) * np.sum(stationary[:, 1:] ** 2, axis=1)
    )
    autocorr = np.divide(numerator, denominator, out=np.zeros_like(numerator), where=denominator > 1e-12)

    freq, power = welch(stationary, fs=1.0, nperseg=30, axis=1)
    power = power[:, 1:]
    freq = freq[1:]
    total = power.sum(axis=1)
    dominant = np.where(total > 1e-12, freq[np.argmax(power, axis=1)], 0.0)
    fraction = np.divide(power, total[:, None], out=np.zeros_like(power), where=total[:, None] > 1e-12)
    return {
        'mean': signal.mean(axis=1), 'std': signal.std(axis=1), 'median': median,
        'p10': q10, 'p90': q90, 'range_80': q90 - q10,
        'slope': (signal @ trend) / (trend @ trend), 'diff_std': change.std(axis=1),
        'diff_abs_mean': np.abs(change).mean(axis=1), 'lag1_corr': autocorr,
        'spectral_power_log': np.log1p(total), 'dominant_hz': dominant,
        'power_0_10hz': fraction[:, freq <= .10].sum(axis=1),
        'power_10_25hz': fraction[:, (freq > .10) & (freq <= .25)].sum(axis=1),
        'power_25_50hz': fraction[:, freq > .25].sum(axis=1),
    }


def make_features(signals, channels):
    data = {}
    for c in channels:
        signal = signals[:, CHANNELS.index(c), :]
        data.update({f'{c}_{name}': value for name, value in channel_features(signal).items()})

    for left, right in combinations(channels, 2):
        a = signals[:, CHANNELS.index(left), :]
        b = signals[:, CHANNELS.index(right), :]
        ac = a - a.mean(axis=1, keepdims=True)
        bc = b - b.mean(axis=1, keepdims=True)
        scale = np.linalg.norm(ac, axis=1) * np.linalg.norm(bc, axis=1)
        data[f'{left}{right}_corr'] = np.divide(
            np.sum(ac * bc, axis=1), scale, out=np.zeros(len(scale)), where=scale > 1e-12
        )
        data[f'{left}{right}_mean_diff'] = (a - b).mean(axis=1)
    return pd.DataFrame(data)


def select_channels(signals, channels):
    return signals[:, [CHANNELS.index(channel) for channel in channels], :]


def contrast_features(signals, channels):
    """Mean colour differences, invariant to a common additive brightness offset."""
    if len(channels) < 2:
        raise ValueError('Colour contrasts require at least two channels')
    means = select_channels(signals, channels).mean(axis=2)
    return np.column_stack([means[:, i] - means[:, j]
                            for i, j in combinations(range(len(channels)), 2)])
