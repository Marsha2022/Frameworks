"""Преобразования признаков, используемые при проверке гипотез (п. 3 лабораторных работ)."""
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin


class QuantileClipper(BaseEstimator, TransformerMixin):
    """Ограничивает значения каждого признака квантилями, найденными на обучающих данных (борьба с выбросами)."""

    def __init__(self, q=0.01):
        self.q = q

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        self.low_ = np.nanquantile(X, self.q, axis=0)          # нижняя граница по каждому признаку
        self.high_ = np.nanquantile(X, 1 - self.q, axis=0)     # верхняя граница
        return self

    def transform(self, X):
        return np.clip(np.asarray(X, dtype=float), self.low_, self.high_)


def add_rolling_features(df, cols, window, groups=None):
    """Скользящее среднее признаков по предыдущим наблюдениям (внутри группы/машины, если groups задан).

    Данные должны быть отсортированы по группе и времени; используются только прошлые значения.
    """
    out = df.copy()
    if groups is None:
        rolled = df[cols].rolling(window=window, min_periods=1).mean()
    else:
        rolled = (df[cols].groupby(np.asarray(groups)).rolling(window=window, min_periods=1).mean()
                  .reset_index(level=0, drop=True).reindex(df.index))
    for c in cols:
        out[f"{c}_ma{window}"] = rolled[c].values
    return out
