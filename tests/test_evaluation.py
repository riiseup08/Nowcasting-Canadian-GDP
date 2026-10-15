import numpy as np
import pandas as pd
import pytest
from sklearn.dummy import DummyRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from sklearn.model_selection import TimeSeriesSplit

from evaluation import prepare_data, evaluate_model, compute_all_models


def data():
    return pd.DataFrame({'date': pd.date_range('2020-01-01', periods=30, freq='MS'),
                         'x': np.arange(30, dtype=float),
                         'gdp_value': 100 + np.arange(30, dtype=float) * 2})


def test_sorting_and_unpublished_target():
    frame = data()
    frame.loc[29, 'gdp_value'] = np.nan
    ordered, train = prepare_data(frame.sample(frac=1, random_state=2), ['x'])
    assert ordered.date.is_monotonic_increasing
    assert len(train) == 29
    assert pd.isna(ordered.iloc[-1].gdp_value)


@pytest.mark.parametrize('problem', ['duplicate', 'missing_date', 'infinity', 'small', 'target'])
def test_invalid_training_data_fails_clearly(problem):
    frame = data()
    features = ['x']
    if problem == 'duplicate':
        frame.loc[1, 'date'] = frame.loc[0, 'date']
    elif problem == 'missing_date':
        frame.loc[0, 'date'] = pd.NaT
    elif problem == 'infinity':
        frame.loc[0, 'x'] = np.inf
    elif problem == 'small':
        frame = frame.head(4)
    else:
        features.append('gdp_value')
    with pytest.raises(ValueError):
        prepare_data(frame, features)


def test_held_out_predictions_never_use_future_targets():
    frame = data()
    X, y = frame[['x']], frame.gdp_value
    _, predicted = evaluate_model(DummyRegressor(), X, y)
    assert predicted.iloc[:6].isna().all()
    assert predicted.iloc[6:12].eq(y.iloc[:6].mean()).all()
    changed = y.copy()
    changed.iloc[12:] = 999999
    _, after = evaluate_model(DummyRegressor(), X, changed)
    pd.testing.assert_series_equal(predicted.iloc[:12], after.iloc[:12])


def test_scaler_is_fitted_only_on_each_training_fold():
    frame = data()
    X, y = frame[['x']], frame.gdp_value
    estimator = make_pipeline(StandardScaler(), SVR(C=100))
    _, predicted = evaluate_model(estimator, X, y)
    for tr, te in TimeSeriesSplit(n_splits=4).split(X):
        scaler = StandardScaler().fit(X.iloc[tr])
        model = SVR(C=100).fit(scaler.transform(X.iloc[tr]), y.iloc[tr])
        np.testing.assert_allclose(predicted.iloc[te], model.predict(scaler.transform(X.iloc[te])))
    assert not hasattr(estimator.named_steps['standardscaler'], 'mean_')


def test_five_models_return_held_out_chart_and_latest_prediction():
    frame = data()
    frame.loc[29, 'gdp_value'] = np.nan
    results, predictions = compute_all_models(frame, ['x'])
    assert len(results) == 5
    assert len(predictions) == 29
    assert all(np.isfinite(r['pred']) and r['cv_mae'] >= 0 for r in results)
    assert predictions.iloc[0, 1:].isna().all()
    # OLS exactly recovers the synthetic linear relationship.
    assert results[0]['pred'] == pytest.approx(158)
    assert results[0]['cv_mae'] < 1e-10
