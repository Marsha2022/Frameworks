"""Собственная реализация алгоритма k ближайших соседей (KNN).

Реализация написана на numpy и совместима с sklearn (наследуется от
BaseEstimator), поэтому её можно подставлять в Pipeline / GridSearchCV
вместо KNeighborsClassifier / KNeighborsRegressor.
"""
import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin
from sklearn.utils.validation import check_is_fitted, validate_data


def pairwise_distances(A, B, p=2):
    """Матрица расстояний между строками A (n, d) и B (m, d).

    p=2 -> евклидово расстояние, p=1 -> манхэттенское.
    """
    if p == 2:
        # ||a - b||^2 = ||a||^2 + ||b||^2 - 2 a.b  (быстрое векторизованное вычисление)
        a2 = np.sum(A ** 2, axis=1)[:, None]
        b2 = np.sum(B ** 2, axis=1)[None, :]
        d2 = a2 + b2 - 2.0 * (A @ B.T)
        np.maximum(d2, 0.0, out=d2)  # защита от отрицательных значений из-за округления
        return np.sqrt(d2)
    if p == 1:
        d = np.zeros((A.shape[0], B.shape[0]))
        for j in range(A.shape[1]):  # цикл по признакам, чтобы не строить тензор (n, m, d)
            d += np.abs(A[:, j][:, None] - B[:, j][None, :])
        return d
    raise ValueError("p должно быть 1 (манхэттенское) или 2 (евклидово)")


class _KNNBase(BaseEstimator):
    """Общая часть: поиск k ближайших соседей и вычисление весов."""

    def __init__(self, n_neighbors=5, weights="uniform", p=2, chunk_size=256):
        self.n_neighbors = n_neighbors
        self.weights = weights
        self.p = p
        self.chunk_size = chunk_size

    def _neighbors(self, X):
        """Для каждой строки X возвращает индексы и расстояния k ближайших обучающих объектов."""
        k = min(self.n_neighbors, self.X_.shape[0])
        all_idx, all_dist = [], []
        for start in range(0, X.shape[0], self.chunk_size):  # пачками, чтобы экономить память
            D = pairwise_distances(X[start:start + self.chunk_size], self.X_, self.p)
            part = np.argpartition(D, k - 1, axis=1)[:, :k]          # k наименьших без полной сортировки
            part_d = np.take_along_axis(D, part, axis=1)
            order = np.argsort(part_d, axis=1, kind="stable")        # сортируем только k найденных
            all_idx.append(np.take_along_axis(part, order, axis=1))
            all_dist.append(np.take_along_axis(part_d, order, axis=1))
        return np.vstack(all_idx), np.vstack(all_dist)

    def _weights(self, dist):
        """Веса соседей: одинаковые или обратно пропорциональные расстоянию."""
        if self.weights == "uniform":
            return np.ones_like(dist)
        if self.weights == "distance":
            w = np.zeros_like(dist)
            zero = dist == 0
            has_zero = zero.any(axis=1)
            w[~has_zero] = 1.0 / dist[~has_zero]
            w[has_zero] = zero[has_zero].astype(float)  # если есть совпадающая точка, учитываем только её
            return w
        raise ValueError("weights должно быть 'uniform' или 'distance'")


class KNNClassifier(ClassifierMixin, _KNNBase):
    """KNN-классификатор: взвешенное голосование k ближайших соседей."""

    def fit(self, X, y):
        X, y = validate_data(self, X, y)
        self.classes_, self.y_idx_ = np.unique(y, return_inverse=True)  # кодируем метки 0..C-1
        self.X_ = X.astype(float)
        return self

    def predict_proba(self, X):
        check_is_fitted(self)
        X = validate_data(self, X, reset=False)
        idx, dist = self._neighbors(X.astype(float))
        w = self._weights(dist)
        proba = np.zeros((X.shape[0], len(self.classes_)))
        labels = self.y_idx_[idx]
        for c in range(len(self.classes_)):  # сумма весов соседей каждого класса
            proba[:, c] = np.sum(w * (labels == c), axis=1)
        return proba / proba.sum(axis=1, keepdims=True)

    def predict(self, X):
        # при равенстве голосов берётся класс с меньшим индексом (как в sklearn)
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]


class KNNRegressor(RegressorMixin, _KNNBase):
    """KNN-регрессор: (взвешенное) среднее целевых значений k ближайших соседей."""

    def fit(self, X, y):
        X, y = validate_data(self, X, y, y_numeric=True)
        self.X_ = X.astype(float)
        self.y_ = y.astype(float)
        return self

    def predict(self, X):
        check_is_fitted(self)
        X = validate_data(self, X, reset=False)
        idx, dist = self._neighbors(X.astype(float))
        w = self._weights(dist)
        return np.sum(w * self.y_[idx], axis=1) / np.sum(w, axis=1)
