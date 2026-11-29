"""Score a raw CSV test set with the saved rental-price pipeline."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys
import joblib
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from modules.config import RAW_ENCODING, TARGET


def predict(model, X: pd.DataFrame):
    """Score raw listings with the saved end-to-end pipeline."""
    return model.predict(X)


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict monthly rent for raw apartment listings")
    parser.add_argument("--test_path", required=True, help="Path to a raw test CSV containing rent_rub")
    parser.add_argument("--model_path", default=str(ROOT / "models/best_rent_model.joblib"),
                        help="Saved end-to-end sklearn Pipeline")
    args = parser.parse_args()

    test_path = Path(args.test_path).expanduser().resolve()
    model_path = Path(args.model_path).expanduser().resolve()
    if not test_path.is_file():
        raise FileNotFoundError(f"Test CSV not found: {test_path}")
    if not model_path.is_file():
        raise FileNotFoundError(f"Model not found: {model_path}. Run notebooks/02_modeling.ipynb first.")

    test = pd.read_csv(test_path, encoding=RAW_ENCODING, dtype={"listing_id": "string"})
    if TARGET not in test:
        raise ValueError(f"Required target column {TARGET!r} is missing; metrics cannot be calculated.")

    model = joblib.load(model_path)
    X = test.drop(columns=[TARGET])
    y_true = test[TARGET]
    predictions = predict(model, X)   
    r2 = r2_score(y_true, predictions)
    mae = mean_absolute_error(y_true, predictions)
    rmse = mean_squared_error(y_true, predictions) ** 0.5

    output = test.copy()
    output["predict"] = predictions
    predictions_path = test_path.with_name(f"{test_path.stem}_predicts.csv")
    output.to_csv(predictions_path, index=False, encoding=RAW_ENCODING)

    metrics_path = test_path.with_name(f"{test_path.stem}_metrics.txt")
    metrics_path.write_text(f"R2={r2:.6f}|MAE={mae:.6f}|RMSE={rmse:.6f}\n", encoding="utf-8")
    print(f"R2={r2:.6f}|MAE={mae:.6f}|RMSE={rmse:.6f}")
    print(f"Predictions: {predictions_path}")
    print(f"Metrics: {metrics_path}")


if __name__ == "__main__":
    main()
