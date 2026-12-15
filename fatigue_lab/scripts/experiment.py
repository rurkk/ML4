"""Nested participant-wise validation for the RGB regression lab."""
import json
from pathlib import Path
from typing import NamedTuple

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

from rgb_data import CHANNEL_SETS, read_dataset
from rgb_models import DEEP, MODELS, SEED, make_model, model_input


class Candidate(NamedTuple):
    model: str
    channels: str
    alpha: float | None = None

    @property
    def key(self):
        suffix = '' if self.alpha is None else f'_{self.alpha}'
        return f'{self.model}_{self.channels}{suffix}'


ORIGINAL = tuple(Candidate(name, channels) for name in MODELS for channels in CHANNEL_SETS)
ALPHAS = (1, 10, 100, 1000, 10000)
CONTRASTS = tuple(Candidate('ContrastRidge', c, a) for c in CHANNEL_SETS if len(c) > 1 for a in ALPHAS)
CANDIDATES = ORIGINAL + CONTRASTS
SEARCHES = {
    'original': ORIGINAL,
    'contrast': CONTRASTS,
    'selected': CANDIDATES,
    'selected_ml': tuple(c for c in CANDIDATES if c.model not in DEEP),
    'selected_dl': tuple(c for c in CANDIDATES if c.model in DEEP),
}
PREDICTION_COLUMNS = ('baseline', *SEARCHES)


def metrics(y, pred, subjects):
    error = pred - y
    _, groups = np.unique(subjects, return_inverse=True)
    count = np.bincount(groups)
    participant_mse = np.bincount(groups, weights=error ** 2) / count
    participant_mae = np.bincount(groups, weights=np.abs(error)) / count
    return {
        'rmse': float(np.sqrt(np.mean(error ** 2))),
        'mae': float(np.mean(np.abs(error))),
        'subject_rmse': float(np.sqrt(np.mean(participant_mse))),
        'subject_mae': float(np.mean(participant_mae)),
    }


def purge(train, valid, recordings):
    return train[~np.isin(recordings[train], recordings[valid])]


def inner_splits(pool, groups, recordings):
    splitter = GroupKFold(n_splits=3)
    for fit, valid in splitter.split(pool, groups=groups[pool]):
        validation = pool[valid]
        yield purge(pool[fit], validation, recordings), validation


def prepare_inputs(signals):
    # All features here are computed independently for each minute.
    tables = {}
    inputs = {}
    for c in CANDIDATES:
        kind = 'raw' if c.model in DEEP else 'tabular'
        if c.model == 'ContrastRidge':
            kind = 'contrast'
        key = (kind, c.channels)
        if key not in tables:
            tables[key] = model_input(signals, c.model, c.channels)
        inputs[c] = tables[key]
    return inputs


def fit_predict(candidate, features, train, valid, y):
    x = features[candidate]
    model = make_model(candidate.model, len(candidate.channels), candidate.alpha)
    model.fit(x[train], y[train])
    prediction = model.predict(x[valid])
    if not np.isfinite(prediction).all():
        raise ValueError(f'Non-finite predictions for {candidate}')
    return prediction


def inner_scores(pool, features, y, groups, recordings, candidates=CANDIDATES):
    predictions = {c: np.full(len(y), np.nan) for c in candidates}
    for train, valid in inner_splits(pool, groups, recordings):
        for c in candidates:
            predictions[c][valid] = fit_predict(c, features, train, valid, y)
    scores = {c: metrics(y[pool], p[pool], groups[pool]) for c, p in predictions.items()}
    if not all(np.isfinite(m['subject_rmse']) for m in scores.values()):
        raise RuntimeError('Missing inner-fold predictions')
    return scores


def best(scores, candidates):
    return min(candidates, key=lambda c: (
        scores[c]['subject_rmse'], scores[c]['subject_mae'], len(c.channels), c,
    ))


def bootstrap_delta(by_subject, method, repetitions=5000):
    base = by_subject[by_subject.method.eq('baseline')].sort_values('subject')
    selected = by_subject[by_subject.method.eq(method)].sort_values('subject')
    if not np.array_equal(base.subject, selected.subject):
        raise ValueError('Bootstrap requires paired predictions')
    rng = np.random.default_rng(SEED)
    sample = rng.integers(len(base), size=(repetitions, len(base)))

    def summarize(observed, draws):
        lo, hi = np.quantile(draws, [.025, .975])
        return {'observed': float(observed), 'low': float(lo), 'high': float(hi)}

    base_mse, selected_mse = (frame.rmse.to_numpy() ** 2 for frame in (base, selected))
    base_mae, selected_mae = (frame.mae.to_numpy() for frame in (base, selected))
    return {
        'repetitions': repetitions,
        'subject_rmse_delta': summarize(
            np.sqrt(selected_mse.mean()) - np.sqrt(base_mse.mean()),
            np.sqrt(selected_mse[sample].mean(axis=1)) - np.sqrt(base_mse[sample].mean(axis=1)),
        ),
        'subject_mae_delta': summarize(
            (selected_mae - base_mae).mean(), (selected_mae - base_mae)[sample].mean(axis=1),
        ),
    }


def score_table(frame):
    return pd.DataFrame([
        {'method': c, **metrics(frame.AU.to_numpy(), frame[c].to_numpy(), frame.subject.to_numpy())}
        for c in PREDICTION_COLUMNS
    ])


def contrast_sensitivity(features, y, groups, recordings):
    """Repeat the whole contrast selection after removing each participant in turn."""
    rows = []
    subjects = np.unique(groups)
    for omitted in subjects:
        pool = np.flatnonzero(groups != omitted)
        reference = np.full(len(y), np.nan)
        predictions = np.full(len(y), np.nan)
        for test in subjects[subjects != omitted]:
            valid = pool[groups[pool] == test]
            train = purge(pool[groups[pool] != test], valid, recordings)
            scores = inner_scores(train, features, y, groups, recordings, CONTRASTS)
            choice = best(scores, CONTRASTS)
            reference[valid] = y[train].mean()
            predictions[valid] = fit_predict(choice, features, train, valid, y)
        base = metrics(y[pool], reference[pool], groups[pool])
        model = metrics(y[pool], predictions[pool], groups[pool])
        rows.append({
            'omitted': int(omitted), 'baseline': base['subject_rmse'],
            'contrast': model['subject_rmse'], 'delta': model['subject_rmse'] - base['subject_rmse'],
        })
    return pd.DataFrame(rows)


def run_experiment(meta, signals, results, progress=print):
    """Recompute all outer predictions and refit the final model."""
    results = Path(results)
    results.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        return _run(meta, signals, results, progress)


def _run(meta, signals, results, progress):
    y = meta.AU.to_numpy()
    groups = meta.subject.to_numpy()
    recordings = np.asarray(meta.recording, dtype=str)
    all_rows = np.arange(len(meta))
    features = prepare_inputs(signals)
    predictions = {c: np.full(len(meta), np.nan) for c in CANDIDATES + PREDICTION_COLUMNS}
    folds = []
    inner_rows = []
    for subject in np.unique(groups):
        valid = all_rows[groups == subject]
        pool = all_rows[groups != subject]
        train = purge(pool, valid, recordings)
        scores = inner_scores(train, features, y, groups, recordings)
        choices = {method: best(scores, options) for method, options in SEARCHES.items()}
        for c in CANDIDATES:
            inner_rows.append({'subject': int(subject), 'candidate': c.key, **scores[c]})
            predictions[c][valid] = fit_predict(c, features, train, valid, y)
        predictions['baseline'][valid] = y[train].mean()
        for method, choice in choices.items():
            predictions[method][valid] = predictions[choice][valid]
            folds.append({
                'subject': int(subject), 'method': method, 'candidate': choice.key,
                **choice._asdict(), 'train_rows': len(train), 'test_rows': len(valid),
                'purged_rows': len(pool) - len(train),
                'inner_subject_rmse': scores[choice]['subject_rmse'],
            })
        progress(f"Участник {subject} — {choices['selected'].key}")

    if not all(np.isfinite(pred).all() for pred in predictions.values()):
        raise RuntimeError('Incomplete outer predictions')

    oof = meta.assign(**{method: predictions[method] for method in PREDICTION_COLUMNS})
    fixed = pd.DataFrame({c.key: predictions[c] for c in CANDIDATES})
    comparison = pd.DataFrame([
        {'candidate': c.key, **c._asdict(), **metrics(y, predictions[c], groups)}
        for c in CANDIDATES
    ]).sort_values(['subject_rmse', 'subject_mae'])
    by_subject = pd.concat([
        score_table(frame).assign(subject=subject, rows=len(frame))
        for subject, frame in oof.groupby('subject')
    ], ignore_index=True)
    by_recording = oof.groupby(['subject', 'recording'], as_index=False)[
        ['AU', *PREDICTION_COLUMNS]
    ].mean()
    sensitivity = contrast_sensitivity(features, y, groups, recordings)

    # Refit on all labelled rows only after computing the outer estimates.
    final_scores = inner_scores(all_rows, features, y, groups, recordings)
    final = best(final_scores, CANDIDATES)
    final_model = make_model(final.model, len(final.channels), final.alpha)
    final_model.fit(features[final], y)
    joblib.dump({'model': final_model, 'name': final.model, 'channels': final.channels,
                 'alpha': final.alpha}, results / 'fitted_model.joblib', compress=3)
    refit = pd.DataFrame([
        {'candidate': c.key, **c._asdict(), **m} for c, m in final_scores.items()
    ]).sort_values(['subject_rmse', 'subject_mae'])
    tables = {
        'oof_predictions': oof, 'fold_selection': pd.DataFrame(folds),
        'inner_scores': pd.DataFrame(inner_rows), 'refit_selection': refit,
        'fixed_predictions': pd.concat([oof[['subject', 'file']], fixed], axis=1),
        'model_comparison': comparison, 'primary_metrics': score_table(oof),
        'subject_metrics': by_subject[['subject', 'method', 'rows', 'rmse', 'mae']],
        'recording_predictions': by_recording, 'recording_metrics': score_table(by_recording),
        'contrast_sensitivity': sensitivity,
    }
    for name, table in tables.items():
        table.to_csv(results / f'{name}.csv', index=False)
    summary = {
        'participants': int(len(np.unique(groups))), 'labeled_minutes': int(len(y)),
        'labeled_recordings': int(len(by_recording)), 'candidates': len(CANDIDATES),
        'final_model': final.model, 'final_channels': final.channels, 'final_alpha': final.alpha,
        'final_inner_subject_rmse': final_scores[final]['subject_rmse'],
        'best_fixed_model': str(comparison.iloc[0].model),
        'best_fixed_channels': str(comparison.iloc[0].channels),
        'bootstrap': bootstrap_delta(by_subject, 'selected'),
        'contrast_bootstrap': bootstrap_delta(by_subject, 'contrast'),
    }
    (results / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    return summary


if __name__ == '__main__':
    root = Path(__file__).resolve().parents[1]
    metadata, rgb = read_dataset(root)
    labeled = metadata.AU.notna()
    run_experiment(metadata.loc[labeled].reset_index(drop=True), rgb[labeled], root / 'data/results')
