import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from .config import CATEGORICAL_COLUMNS, NUMERIC_COLUMNS, DROPPED_FEATURES


class ListingFeatureEngineer(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        self.feature_names_in_ = list(X.columns)
        return self

    def transform(self, X):
        X = X.copy()
        date = pd.to_datetime(X["publication_date"], errors="coerce")
        X["publication_month"] = date.dt.month.astype(float)
        X["publication_dayofyear"] = date.dt.dayofyear.astype(float)
        X = X.drop(columns=[c for c in ["publication_date", *DROPPED_FEATURES] if c in X.columns])
        return X

    def get_feature_names_out(self, input_features=None):
        cols = list(input_features if input_features is not None else self.feature_names_in_)
        cols = [c for c in cols if c not in ("publication_date", *DROPPED_FEATURES)]
        cols += ["publication_month", "publication_dayofyear"]
        return np.asarray(cols, dtype=object)


def make_preprocessor():
    numeric = Pipeline([
        ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
        ("scaler", StandardScaler()),
    ])
    categorical = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])
    return ColumnTransformer([
        ("numeric", numeric, NUMERIC_COLUMNS),
        ("categorical", categorical, CATEGORICAL_COLUMNS),
    ], remainder="drop", verbose_feature_names_out=False)


def make_pipeline(regressor):
    return Pipeline([
        ("features", ListingFeatureEngineer()),
        ("renovation", RenovationNormalizer()),
        ("preprocess", make_preprocessor()),
        ("model", regressor),
    ])


class RenovationNormalizer(BaseEstimator, TransformerMixin):

    SYNONYMS = {
        "косметика": "косметический",
        "косм.": "косметический",
        "косметический ремонт": "косметический",
        "евро": "евроремонт",
        "евро-ремонт": "евроремонт",
        "дизайн": "дизайнерский",
        "дизайнерский ремонт": "дизайнерский",
        "авторский": "дизайнерский",
        "нет ремонта": "без ремонта",
        "требует ремонта": "без ремонта",
    }
    MISSING_LABEL = "не указано"

    def __init__(self, column: str = "renovation"):
        self.column = column

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()
        s = (X[self.column]
             .astype("string")
             .str.replace("\u00a0", " ", regex=False)   
             .str.replace(r"\s+", " ", regex=True)      
             .str.strip()
             .str.lower())                              
        X[self.column] = s.replace(self.SYNONYMS).fillna(self.MISSING_LABEL)
        return X