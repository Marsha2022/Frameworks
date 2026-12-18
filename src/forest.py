"""Собственная реализация случайного леса (ЛР4) на основе собственного решающего дерева (src/tree.py).

Идея: бэггинг + случайные подпространства признаков. Каждое дерево обучается на бутстрэп-выборке (объекты выбираются
с возвращением), в каждом узле дерево рассматривает только случайное подмножество признаков (max_features).
Предсказание леса - усреднение вероятностей классов (классификация) или значений (регрессия) по всем деревьям.
Дополнительно считается out-of-bag оценка качества: каждый объект предсказывается только теми деревьями,
в бутстрэп-выборку которых он не попал.
"""
import numpy as np
from joblib import Parallel, delayed
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin
from sklearn.metrics import accuracy_score, r2_score
from sklearn.utils import check_random_state
from sklearn.utils.validation import check_is_fitted, validate_data

from .tree import DecisionTreeClassifierOwn, DecisionTreeRegressorOwn


def _fit_one_tree(tree, X, y, seed, bootstrap):
    """Обучает одно дерево на бутстрэп-выборке; возвращает дерево и индексы выбранных объектов."""
    n = X.shape[0]
    idx = np.random.RandomState(seed).randint(0, n, n) if bootstrap else np.arange(n)   # выборка с возвращением
    tree.fit(X[idx], y[idx])
    return tree, idx


class _ForestBase(BaseEstimator):
    """Общий код леса: обучение деревьев (при желании параллельно), out-of-bag оценка, важность признаков."""

    def _build_forest(self, X, y):
        rng = check_random_state(self.random_state)
        seeds = rng.randint(0, 2 ** 31 - 1, self.n_estimators)          # свой seed для каждого дерева
        trees = [self._make_tree(int(s)) for s in seeds]
        fitted = Parallel(n_jobs=self.n_jobs)(
            delayed(_fit_one_tree)(t, X, y, int(s), self.bootstrap) for t, s in zip(trees, seeds))
        self.estimators_ = [f[0] for f in fitted]
        self._in_bag = [f[1] for f in fitted]
        self.feature_importances_ = np.mean([t.feature_importances_ for t in self.estimators_], axis=0)

    def _oob_mask(self, n):
        """Для каждого дерева - булева маска объектов, не попавших в его бутстрэп-выборку."""
        masks = []
        for idx in self._in_bag:
            m = np.ones(n, dtype=bool)
            m[idx] = False
            masks.append(m)
        return masks


class RandomForestClassifierOwn(ClassifierMixin, _ForestBase):
    """Случайный лес для классификации (criterion: 'gini' или 'entropy')."""

    def __init__(self, n_estimators=100, criterion="gini", max_depth=None, min_samples_split=2, min_samples_leaf=1,
                 max_features="sqrt", bootstrap=True, oob_score=False, n_jobs=1, random_state=None):
        self.n_estimators = n_estimators
        self.criterion = criterion
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.bootstrap = bootstrap
        self.oob_score = oob_score
        self.n_jobs = n_jobs
        self.random_state = random_state

    def _make_tree(self, seed):
        return DecisionTreeClassifierOwn(criterion=self.criterion, max_depth=self.max_depth,
                                         min_samples_split=self.min_samples_split, min_samples_leaf=self.min_samples_leaf,
                                         max_features=self.max_features, random_state=seed)

    def fit(self, X, y):
        X, y = validate_data(self, X, y)
        X = X.astype(float)
        self.classes_, y_idx = np.unique(y, return_inverse=True)         # метки кодируются числами 0..K-1
        self._build_forest(X, y_idx)
        if self.oob_score:
            self._compute_oob(X, y_idx)
        return self

    def _tree_proba(self, tree, X):
        """Вероятности дерева, выровненные по всем классам леса (в бутстрэп-выборке могли отсутствовать некоторые классы)."""
        out = np.zeros((X.shape[0], len(self.classes_)))
        out[:, tree.classes_] = tree.predict_proba(X)
        return out

    def _compute_oob(self, X, y_idx):
        n = X.shape[0]
        proba = np.zeros((n, len(self.classes_)))
        count = np.zeros(n)
        for tree, mask in zip(self.estimators_, self._oob_mask(n)):
            if mask.any():
                proba[mask] += self._tree_proba(tree, X[mask])
                count[mask] += 1
        ok = count > 0
        self.oob_score_ = accuracy_score(y_idx[ok], np.argmax(proba[ok], axis=1))   # доля верных OOB-предсказаний

    def predict_proba(self, X):
        check_is_fitted(self)
        X = validate_data(self, X, reset=False).astype(float)
        return np.mean([self._tree_proba(t, X) for t in self.estimators_], axis=0)   # усреднение по деревьям

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]


class RandomForestRegressorOwn(RegressorMixin, _ForestBase):
    """Случайный лес для регрессии (критерий деревьев - сумма квадратов отклонений)."""

    def __init__(self, n_estimators=100, criterion="squared_error", max_depth=None, min_samples_split=2,
                 min_samples_leaf=1, max_features=1.0, bootstrap=True, oob_score=False, n_jobs=1, random_state=None):
        self.n_estimators = n_estimators
        self.criterion = criterion
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.bootstrap = bootstrap
        self.oob_score = oob_score
        self.n_jobs = n_jobs
        self.random_state = random_state

    def _make_tree(self, seed):
        return DecisionTreeRegressorOwn(max_depth=self.max_depth, min_samples_split=self.min_samples_split,
                                        min_samples_leaf=self.min_samples_leaf, max_features=self.max_features,
                                        random_state=seed)

    def fit(self, X, y):
        X, y = validate_data(self, X, y, y_numeric=True)
        X, y = X.astype(float), y.astype(float)
        self._build_forest(X, y)
        if self.oob_score:
            self._compute_oob(X, y)
        return self

    def _compute_oob(self, X, y):
        n = X.shape[0]
        pred, count = np.zeros(n), np.zeros(n)
        for tree, mask in zip(self.estimators_, self._oob_mask(n)):
            if mask.any():
                pred[mask] += tree.predict(X[mask])
                count[mask] += 1
        ok = count > 0
        self.oob_score_ = r2_score(y[ok], pred[ok] / count[ok])         # R^2 по OOB-предсказаниям

    def predict(self, X):
        check_is_fitted(self)
        X = validate_data(self, X, reset=False).astype(float)
        return np.mean([t.predict(X) for t in self.estimators_], axis=0)
