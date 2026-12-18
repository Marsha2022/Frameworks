"""Собственная реализация градиентного бустинга над решающими деревьями (ЛР5).

Идея: модель строится как сумма небольших деревьев F(x) = F0 + lr * sum_m h_m(x). Каждое следующее дерево обучается
на антиградиенте функции потерь по текущим предсказаниям («псевдоостаткам»):
  регрессия (MSE)           : r = y - F;
  классификация (log-loss)  : r = y - p, где p = sigmoid(F) (бинарная) или softmax(F) (несколько классов).
Для классификации значения в листьях пересчитываются шагом Ньютона (Фридман): gamma = sum(r) / sum(p * (1 - p)).
Слабый алгоритм - собственное регрессионное дерево (src/tree.py). Поддерживаются стохастический бустинг
(subsample), ограничение признаков в узле (max_features) и пошаговые предсказания (staged_*).
"""
import numpy as np
from scipy.special import expit, softmax
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin
from sklearn.utils import check_random_state
from sklearn.utils.validation import check_is_fitted, validate_data

from .tree import DecisionTreeRegressorOwn


class _BoostingBase(BaseEstimator):
    """Общие элементы: создание слабого дерева и выбор подвыборки объектов для стохастического бустинга."""

    def _new_tree(self, seed):
        return DecisionTreeRegressorOwn(max_depth=self.max_depth, min_samples_split=self.min_samples_split,
                                        min_samples_leaf=self.min_samples_leaf, max_features=self.max_features,
                                        random_state=seed)

    def _subsample_idx(self, n, rng):
        if self.subsample >= 1.0:
            return np.arange(n)
        return rng.choice(n, size=max(1, int(self.subsample * n)), replace=False)   # выборка без возвращения


class GradientBoostingRegressorOwn(RegressorMixin, _BoostingBase):
    """Градиентный бустинг для регрессии (функция потерь - MSE)."""

    def __init__(self, n_estimators=100, learning_rate=0.1, max_depth=3, min_samples_split=2, min_samples_leaf=1,
                 subsample=1.0, max_features=None, random_state=None):
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.subsample = subsample
        self.max_features = max_features
        self.random_state = random_state

    def fit(self, X, y):
        X, y = validate_data(self, X, y, y_numeric=True)
        X, y = X.astype(float), y.astype(float)
        rng = check_random_state(self.random_state)
        self.init_ = y.mean()                                            # начальное предсказание - среднее цели
        F = np.full(len(y), self.init_)
        self.estimators_, self.train_loss_ = [], []
        for m in range(self.n_estimators):
            residual = y - F                                             # антиградиент MSE
            idx = self._subsample_idx(len(y), rng)
            tree = self._new_tree(int(rng.randint(0, 2 ** 31 - 1))).fit(X[idx], residual[idx])
            F += self.learning_rate * tree.predict(X)                    # шаг по направлению дерева
            self.estimators_.append(tree)
            self.train_loss_.append(float(np.mean((y - F) ** 2)))
        return self

    def staged_predict(self, X):
        """Предсказания после каждой итерации бустинга (для кривых качества)."""
        check_is_fitted(self)
        X = validate_data(self, X, reset=False).astype(float)
        F = np.full(X.shape[0], self.init_)
        for tree in self.estimators_:
            F = F + self.learning_rate * tree.predict(X)
            yield F.copy()

    def predict(self, X):
        check_is_fitted(self)
        X = validate_data(self, X, reset=False).astype(float)
        return self.init_ + self.learning_rate * sum(t.predict(X) for t in self.estimators_)


class GradientBoostingClassifierOwn(ClassifierMixin, _BoostingBase):
    """Градиентный бустинг для классификации (log-loss): бинарная сигмоида или softmax для нескольких классов."""

    def __init__(self, n_estimators=100, learning_rate=0.1, max_depth=3, min_samples_split=2, min_samples_leaf=1,
                 subsample=1.0, max_features=None, random_state=None):
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.subsample = subsample
        self.max_features = max_features
        self.random_state = random_state

    @staticmethod
    def _newton_leaves(tree, X_sub, r, hess, scale):
        """Пересчитывает значения листьев: gamma = scale * sum(r) / sum(p(1-p)) по объектам листа (шаг Ньютона)."""
        leaf = tree._apply(X_sub)
        num = np.bincount(leaf, weights=r, minlength=tree.node_count_)
        den = np.bincount(leaf, weights=hess, minlength=tree.node_count_)
        tree.value_ = np.where(den > 1e-12, scale * num / np.maximum(den, 1e-12), 0.0)

    def fit(self, X, y):
        X, y = validate_data(self, X, y)
        X = X.astype(float)
        self.classes_, y_idx = np.unique(y, return_inverse=True)
        K, n = len(self.classes_), len(y_idx)
        if K < 2:
            raise ValueError("нужно минимум 2 класса")
        rng = check_random_state(self.random_state)
        self.estimators_ = []
        if K == 2:
            pbar = np.clip(y_idx.mean(), 1e-6, 1 - 1e-6)
            self.init_ = np.log(pbar / (1 - pbar))                       # логит априорной вероятности
            F = np.full(n, self.init_)
            for m in range(self.n_estimators):
                p = expit(F)
                r = y_idx - p                                            # антиградиент log-loss
                idx = self._subsample_idx(n, rng)
                tree = self._new_tree(int(rng.randint(0, 2 ** 31 - 1))).fit(X[idx], r[idx])
                self._newton_leaves(tree, X[idx], r[idx], (p * (1 - p))[idx], 1.0)
                F += self.learning_rate * tree.predict(X)
                self.estimators_.append([tree])
        else:
            Y = np.eye(K)[y_idx]
            prior = np.clip(Y.mean(axis=0), 1e-6, None)
            self.init_ = np.log(prior)                                   # логарифмы априорных вероятностей классов
            F = np.tile(self.init_, (n, 1))
            for m in range(self.n_estimators):
                P = softmax(F, axis=1)
                idx = self._subsample_idx(n, rng)
                stage = []
                for k in range(K):                                       # по одному дереву на класс
                    r = Y[:, k] - P[:, k]
                    tree = self._new_tree(int(rng.randint(0, 2 ** 31 - 1))).fit(X[idx], r[idx])
                    self._newton_leaves(tree, X[idx], r[idx], (P[:, k] * (1 - P[:, k]))[idx], (K - 1) / K)
                    F[:, k] += self.learning_rate * tree.predict(X)
                    stage.append(tree)
                self.estimators_.append(stage)
        return self

    def _raw_stages(self, X):
        """Необработанные оценки F (логиты) после каждой итерации."""
        K = len(self.classes_)
        F = np.full(X.shape[0], self.init_) if K == 2 else np.tile(self.init_, (X.shape[0], 1))
        for stage in self.estimators_:
            if K == 2:
                F = F + self.learning_rate * stage[0].predict(X)
            else:
                F = F + self.learning_rate * np.column_stack([t.predict(X) for t in stage])
            yield F.copy()

    def _proba_from_raw(self, F):
        if len(self.classes_) == 2:
            p1 = expit(F)
            return np.column_stack([1 - p1, p1])
        return softmax(F, axis=1)

    def staged_predict_proba(self, X):
        """Вероятности классов после каждой итерации бустинга."""
        check_is_fitted(self)
        X = validate_data(self, X, reset=False).astype(float)
        for F in self._raw_stages(X):
            yield self._proba_from_raw(F)

    def predict_proba(self, X):
        check_is_fitted(self)
        X = validate_data(self, X, reset=False).astype(float)
        F = None
        for F in self._raw_stages(X):
            pass
        return self._proba_from_raw(F)

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]
