import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def regression_metrics(y_true, y_pred):
    return {
        "R2": float(r2_score(y_true, y_pred)),
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
    }


def score_pipelines(candidates, X_train, y_train, X_valid, y_valid):
    rows = []
    for name, estimator in candidates.items():
        estimator.fit(X_train, y_train)
        pred = estimator.predict(X_valid)
        rows.append({"model": name, **regression_metrics(y_valid, pred)})
    return pd.DataFrame(rows).sort_values("MAE").reset_index(drop=True)
