from pathlib import Path
import csv
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from .config import RANDOM_STATE, TARGET, RAW_ENCODING, TEST_SIZE, VALIDATION_SIZE_OF_DEVELOPMENT, MIN_POSSIBLE_RENT


def read_source(path: str | Path, encoding: str = RAW_ENCODING) -> pd.DataFrame:
    return pd.read_csv(path, encoding=encoding)


def prepare_splits(raw_path: str | Path, interim_dir: str | Path,
                   processed_dir: str | Path, encoding: str = RAW_ENCODING):
    raw_path = Path(raw_path)
    interim_dir, processed_dir = Path(interim_dir), Path(processed_dir)
    interim_dir.mkdir(parents=True, exist_ok=True)
    processed_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(raw_path, encoding=encoding)
    df["_source_row"] = np.arange(len(df), dtype=int)
    n_raw = len(df)
    exact_dupes = int(df.drop(columns="_source_row").duplicated().sum())
    df = df.drop_duplicates(subset=list(df.columns.drop("_source_row")), keep="first")
    missing_target = int(df[TARGET].isna().sum())
    df = df.dropna(subset=[TARGET]).copy()

    dev, test = train_test_split(df, test_size=TEST_SIZE, random_state=RANDOM_STATE, shuffle=True)
    train, valid = train_test_split(
        dev, test_size=VALIDATION_SIZE_OF_DEVELOPMENT,
        random_state=RANDOM_STATE, shuffle=True,
    )

    source_lines = raw_path.read_bytes().splitlines(keepends=True)
    header = source_lines[0]
    test_lines = [source_lines[1 + int(i)] for i in test["_source_row"].tolist()]
    test_path = interim_dir / "test_raw.csv"
    test_path.write_bytes(header + b"".join(test_lines))

    cols = [c for c in df.columns if c != "_source_row"]
    train.loc[:, cols].to_csv(processed_dir / "train.csv", index=False, encoding=encoding)
    valid.loc[:, cols].to_csv(processed_dir / "validation.csv", index=False, encoding=encoding)

    summary = {
        "rows_raw": n_raw,
        "exact_duplicates_removed": exact_dupes,
        "missing_target_removed": missing_target,
        "rows_after_allowed_cleaning": len(df),
        "train_rows": len(train), "validation_rows": len(valid), "test_rows": len(test),
        "test_path": str(test_path),
    }
    return train[cols].copy(), valid[cols].copy(), test.drop(columns="_source_row")[cols].copy(), summary


def inspect_csv_dialect(path: str | Path):
    raw = Path(path).read_bytes()
    text = raw.decode(RAW_ENCODING)
    sample = text[:8192]
    try:
        dialect = csv.Sniffer().sniff(sample, delimiters=",;\t|")
        delimiter = dialect.delimiter
    except csv.Error:
        delimiter = ","
    return {"encoding": RAW_ENCODING, "delimiter": delimiter, "bytes": len(raw),
            "line_count_including_header": len(text.splitlines())}


def drop_impossible_targets(df: pd.DataFrame, target: str = TARGET,
                            min_price: float = MIN_POSSIBLE_RENT) -> tuple[pd.DataFrame, int]:
    """Remove rows with physically impossible rent. ONLY for the training part
    (task: outlier handling is allowed after the split, on the development data)."""
    mask = df[target] < min_price
    n_dropped = int(mask.sum())
    return df.loc[~mask].copy(), n_dropped


def logical_contradictions(df: pd.DataFrame) -> pd.DataFrame:
    """Boolean detectors of physically impossible rows. Audit only — nothing is
    dropped. NaN is 'unknown', not a violation (comparisons with NaN -> False)."""
    return pd.DataFrame({
        "floor_gt_floors_total":      df["floor"] > df["floors_total"],
        "floor_le_zero":              df["floor"] <= 0,
        "floors_total_le_zero":       df["floors_total"] <= 0,
        "living_area_gt_total_area":  df["living_area"] > df["total_area"],
        "living_plus_kitchen_gt_total": df["living_area"] + df["kitchen_area"] > df["total_area"],
        "total_area_le_zero":         df["total_area"] <= 0,
        "year_built_out_of_range":    (df["year_built"] < 1850) | (df["year_built"] > 2026),
        "ceiling_height_out_of_range": (df["ceiling_height"] < 2.0) | (df["ceiling_height"] > 6.0),
        "metro_distance_negative":    df["metro_distance_m"] < 0,
        "distance_to_center_negative": df["distance_to_center_km"] < 0,
        "photos_count_negative":      df["photos_count"] < 0,
        "balcony_negative":           df["balcony"] < 0,
    })