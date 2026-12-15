"""Classical and neural regressors for one-minute RGB signals."""
import numpy as np
import torch
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from torch import nn

from rgb_data import contrast_features, make_features, select_channels

SEED = 42
TABULAR = ('Ridge', 'SVR', 'ExtraTrees', 'HistGradientBoosting')
DEEP = ('MLP', 'CNN1D')
MODELS = TABULAR + DEEP


def model_input(signals, name, channels):
    if name == 'ContrastRidge':
        return contrast_features(signals, channels)
    if name in DEEP:
        return select_channels(signals, channels)
    return make_features(signals, channels).to_numpy()


def make_model(name, n_channels, alpha=None):
    if name == 'ContrastRidge':
        return make_pipeline(StandardScaler(), Ridge(alpha=alpha))
    if name == 'Ridge':
        return make_pipeline(StandardScaler(), Ridge(alpha=10.0))
    if name == 'SVR':
        return make_pipeline(StandardScaler(), SVR(C=2.0, epsilon=0.1))
    if name == 'ExtraTrees':
        return ExtraTreesRegressor(
            n_estimators=64, min_samples_leaf=6, max_features=.8, random_state=SEED, n_jobs=1,
        )
    if name == 'HistGradientBoosting':
        return HistGradientBoostingRegressor(
            max_iter=80, max_leaf_nodes=15, min_samples_leaf=18, l2_regularization=1.0,
            early_stopping=False, random_state=SEED,
        )
    if name in DEEP:
        return NeuralRegressor(name, n_channels)
    raise ValueError(f'Unknown model: {name}')


class NeuralRegressor:
    def __init__(self, architecture, n_channels):
        self.architecture = architecture
        self.n_channels = n_channels

    def _build(self):
        if self.architecture == 'MLP':
            return nn.Sequential(
                nn.Flatten(), nn.Linear(60 * self.n_channels, 48), nn.GELU(),
                nn.Dropout(.15), nn.Linear(48, 24), nn.GELU(), nn.Linear(24, 1),
            )
        return nn.Sequential(
            nn.Conv1d(self.n_channels, 12, 7, padding=3), nn.GELU(), nn.AvgPool1d(2),
            nn.Conv1d(12, 16, 5, padding=2), nn.GELU(), nn.AvgPool1d(2),
            nn.Conv1d(16, 16, 3, padding=1), nn.GELU(), nn.AdaptiveAvgPool1d(3),
            nn.Flatten(), nn.Dropout(.15), nn.Linear(48, 1),
        )

    def _transform(self, x):
        standardized = (x - self.x_mean) / self.x_scale
        return torch.as_tensor(standardized, dtype=torch.float32)

    def fit(self, x, y):
        torch.manual_seed(SEED)
        self.x_mean = x.mean(axis=(0, 2), keepdims=True)
        self.x_scale = np.maximum(x.std(axis=(0, 2), keepdims=True), 1e-8)
        self.y_mean = float(np.mean(y))
        self.y_scale = max(float(np.std(y)), 1e-8)
        signals = self._transform(x)
        target = torch.as_tensor((y - self.y_mean) / self.y_scale, dtype=torch.float32)
        self.network = self._build()
        optimizer = torch.optim.AdamW(self.network.parameters(), lr=.002, weight_decay=.001)
        self.network.train()
        for _ in range(16):
            for batch in torch.randperm(len(signals)).split(64):
                prediction = self.network(signals[batch]).squeeze(1)
                loss = nn.functional.mse_loss(prediction, target[batch])
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
        return self

    def predict(self, x):
        self.network.eval()
        with torch.inference_mode():
            output = self.network(self._transform(x)).squeeze(1).numpy()
        return output.astype(float) * self.y_scale + self.y_mean
