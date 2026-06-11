"""Gradient-boosting 1X2 model (XGBoost) over the engineered feature table.

Consumes the leakage-safe features (Elo gap, form, rest/congestion, squad-strength diffs)
and predicts P(H/D/A). XGBoost handles missing values natively, so sparse features (squad
strength before 2019, weather) are fine — the model learns a default direction.

Labels are encoded H->0, D->1, A->2 so ``predict_proba`` columns come out already ordered
[H, D, A], matching the rest of the codebase.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from xgboost import XGBClassifier

_LABEL = {"H": 0, "D": 1, "A": 2}


class GBMModel:
    def __init__(self, features: list[str], *, n_estimators: int = 600,
                 learning_rate: float = 0.05, max_depth: int = 4,
                 subsample: float = 0.8, colsample_bytree: float = 0.8,
                 min_child_weight: float = 5.0, reg_lambda: float = 1.0,
                 random_state: int = 42):
        self.features = features
        self._kwargs = dict(
            objective="multi:softprob", num_class=3,
            n_estimators=n_estimators, learning_rate=learning_rate,
            max_depth=max_depth, subsample=subsample,
            colsample_bytree=colsample_bytree, min_child_weight=min_child_weight,
            reg_lambda=reg_lambda, eval_metric="mlogloss",
            random_state=random_state, n_jobs=4, tree_method="hist",
        )
        self.clf: XGBClassifier | None = None

    def fit(self, train: pd.DataFrame, val: pd.DataFrame | None = None) -> "GBMModel":
        x = train[self.features]
        y = train["result"].map(_LABEL).to_numpy()
        if val is not None and len(val):
            self.clf = XGBClassifier(early_stopping_rounds=40, **self._kwargs)
            self.clf.fit(x, y, eval_set=[(val[self.features], val["result"].map(_LABEL).to_numpy())],
                         verbose=False)
        else:
            self.clf = XGBClassifier(**self._kwargs)
            self.clf.fit(x, y)
        return self

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        if self.clf is None:
            raise RuntimeError("GBMModel.fit must be called before predict_proba")
        # classes_ are [0,1,2] -> columns already ordered [H, D, A]
        return self.clf.predict_proba(df[self.features])

    def feature_importance(self) -> pd.Series:
        # Fitted via the sklearn API with a DataFrame, so real column names are preserved.
        score = self.clf.get_booster().get_score(importance_type="gain")
        return pd.Series(score).sort_values(ascending=False)
