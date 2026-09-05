"""Chronological model evaluation shared by the dashboard, agent and trainer.

These are revised-data backtests, not vintage-aware real-time simulations.
"""
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

TARGET = 'gdp_value'


def prepare_data(df, feature_cols, n_splits=4):
    """Validate and order observations before any positional time-series split."""
    if not feature_cols or len(set(feature_cols)) != len(feature_cols):
        raise ValueError('Provide a non-empty, unique feature list.')
    if TARGET in feature_cols or 'date' in feature_cols:
        raise ValueError('Features must exclude the target and date.')
    frame = df.copy()
    frame['date'] = pd.to_datetime(frame['date'], errors='raise')
    if frame['date'].isna().any() or frame['date'].dt.to_period('M').duplicated().any():
        raise ValueError('Expected one observation per month with valid dates.')
    frame = frame.sort_values('date').reset_index(drop=True)
    if not np.isfinite(frame[feature_cols].to_numpy(dtype=float)).all():
        raise ValueError('Predictors must be numeric and finite; run the transform first.')
    train = frame[frame[TARGET].notna()].copy()
    if len(train) <= n_splits:
        raise ValueError(f'At least {n_splits + 1} published GDP observations are required.')
    if not np.isfinite(train[TARGET].to_numpy(dtype=float)).all():
        raise ValueError('Published GDP values must be finite.')
    return frame, train


def evaluate_model(estimator, X, y, n_splits=4):
    """Return fold-mean MAE and held-out predictions; initial window stays NaN."""
    predictions = pd.Series(np.nan, index=X.index, dtype=float)
    scores = []
    for tr, te in TimeSeriesSplit(n_splits=n_splits).split(X):
        fitted = clone(estimator).fit(X.iloc[tr], y.iloc[tr])
        forecast = fitted.predict(X.iloc[te])
        predictions.iloc[te] = forecast
        scores.append(mean_absolute_error(y.iloc[te], forecast))
    return float(np.mean(scores)), predictions


def model_specs():
    return [
        ('OLS Regression', LinearRegression()),
        ('Ridge Regression', Ridge(alpha=1.0, random_state=42)),
        # The scaler is fitted separately inside every training fold.
        ('SVR (RBF)', make_pipeline(StandardScaler(), SVR(kernel='rbf', C=100, gamma='scale'))),
        ('Gradient Boosting', GradientBoostingRegressor(n_estimators=100, learning_rate=0.1, max_depth=3, random_state=42)),
        ('Random Forest', RandomForestRegressor(n_estimators=100, random_state=42)),
    ]


def compute_all_models(df, feature_cols):
    frame, train = prepare_data(df, feature_cols)
    X, y = train[feature_cols], train[TARGET]
    predictions = train[['date']].copy()
    results = []
    for name, estimator in model_specs():
        mae, held_out = evaluate_model(estimator, X, y)
        predictions[name] = held_out
        fitted = clone(estimator).fit(X, y)
        results.append({
            'name': name,
            'pred': float(fitted.predict(frame.iloc[[-1]][feature_cols])[0]),
            'cv_mae': mae,
            'cv_pct': 100 * mae / abs(float(y.mean())) if y.mean() != 0 else float('nan'),
        })
    return results, predictions
