"""Собственная реализация решающего дерева (CART) для классификации и регрессии (ЛР3).

Алгоритм: жадное рекурсивное разбиение. В каждом узле перебираются все признаки (или случайное подмножество
max_features) и все пороги между соседними различными значениями; выбирается разбиение с наибольшим уменьшением
неоднородности (Gini / энтропия для классификации, сумма квадратов отклонений для регрессии).
Поиск порога векторизован: значения сортируются, накопленные суммы позволяют вычислить качество
всех порогов сразу. Дерево строится итеративно (без рекурсии), хранится в виде массивов.
Класс совместим с sklearn (BaseEstimator), поддерживает max_features и random_state (пригодится для случайного леса).
"""
import numpy as np
from scipy.special import xlogy
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin
from sklearn.utils import check_random_state
from sklearn.utils.validation import check_is_fitted, validate_data


def _resolve_max_features(mf, d):
    """Число признаков, рассматриваемых в каждом узле."""
    if mf is None:
        return d
    if mf == "sqrt":
        return max(1, int(np.sqrt(d)))
    if mf == "log2":
        return max(1, int(np.log2(d)))
    if isinstance(mf, float):
        return max(1, int(mf * d))
    return max(1, min(int(mf), d))


def _impurity_from_counts(counts, criterion):
    """Неоднородность по счётчикам классов; counts имеет форму (..., C). Возвращает форму (...)."""
    total = counts.sum(axis=-1, keepdims=True)
    p = counts / np.maximum(total, 1)
    if criterion == "gini":
        return 1.0 - np.sum(p ** 2, axis=-1)
    return -np.sum(xlogy(p, p), axis=-1) / np.log(2.0)  # энтропия в битах (как в sklearn)


class _TreeBase(BaseEstimator):
    """Общий алгоритм построения дерева; подклассы задают способ оценки узла и поиска порога."""

    def _fit_tree(self, X, target):
        n, d = X.shape
        rng = check_random_state(self.random_state)
        k = _resolve_max_features(self.max_features, d)
        feature, threshold, left, right, value, n_node_samples, impurity = [], [], [], [], [], [], []
        importances = np.zeros(d)
        stack = [(np.arange(n), 0, -1, 0)]          # (индексы объектов узла, глубина, родитель, 0=левый/1=правый)
        while stack:
            idx, depth, parent, side = stack.pop()
            node = len(feature)
            feature.append(-1); threshold.append(np.nan); left.append(-1); right.append(-1)
            val, imp = self._node_stats(idx)
            value.append(val); impurity.append(imp); n_node_samples.append(len(idx))
            if parent >= 0:
                (left if side == 0 else right)[parent] = node
            m = len(idx)
            # условия остановки: глубина, размер узла, чистота узла
            if ((self.max_depth is not None and depth >= self.max_depth) or m < self.min_samples_split
                    or m < 2 * self.min_samples_leaf or imp <= 1e-12):
                continue
            feats = np.arange(d) if k >= d else rng.choice(d, size=k, replace=False)
            best = self._best_split(X[idx][:, feats], idx, imp)
            if best is None:
                continue
            j, thr, gain = best
            f = feats[j]
            if gain / n < self.min_impurity_decrease:
                continue
            go_left = X[idx, f] <= thr
            feature[node], threshold[node] = f, thr
            importances[f] += gain                   # суммарное уменьшение неоднородности по признаку
            stack.append((idx[~go_left], depth + 1, node, 1))
            stack.append((idx[go_left], depth + 1, node, 0))
        self.feature_ = np.array(feature)
        self.threshold_ = np.array(threshold)
        self.left_ = np.array(left)
        self.right_ = np.array(right)
        self.value_ = np.array(value)
        self.n_node_samples_ = np.array(n_node_samples)
        self.impurity_ = np.array(impurity)
        self.node_count_ = len(feature)
        self.n_leaves_ = int(np.sum(self.feature_ < 0))
        s = importances.sum()
        self.feature_importances_ = importances / s if s > 0 else importances
        # глубина дерева
        depth_arr = np.zeros(self.node_count_, dtype=int)
        for i in range(self.node_count_):
            if self.feature_[i] >= 0:
                depth_arr[self.left_[i]] = depth_arr[self.right_[i]] = depth_arr[i] + 1
        self.depth_ = int(depth_arr.max())

    def _choose(self, score, Xs, m):
        """Выбор лучшего порога по матрице оценок score (позиции x признаки); Xs - отсортированные значения."""
        msl = self.min_samples_leaf
        lo, hi = msl - 1, m - msl                                   # допустимые позиции разреза: lo .. hi-1
        distinct = Xs[lo:hi] < Xs[lo + 1:hi + 1]                    # разрез возможен только между разными значениями
        score = np.where(distinct, score, np.inf)
        if not np.isfinite(score).any():
            return None
        flat = np.argmin(score)
        pos, j = np.unravel_index(flat, score.shape)
        i = lo + pos
        thr = (Xs[i, j] + Xs[i + 1, j]) / 2.0
        if thr >= Xs[i + 1, j]:                                     # защита от округления
            thr = Xs[i, j]
        return j, thr, score[pos, j]

    def _apply(self, X):
        """Для каждого объекта находит номер листа, в который он попадает."""
        n = X.shape[0]
        node = np.zeros(n, dtype=int)
        rows = np.arange(n)
        while True:
            f = self.feature_[node]
            internal = f >= 0
            if not internal.any():
                return node
            x_val = X[rows, np.where(internal, f, 0)]
            nxt = np.where(x_val <= self.threshold_[node], self.left_[node], self.right_[node])
            node = np.where(internal, nxt, node)


class DecisionTreeClassifierOwn(ClassifierMixin, _TreeBase):
    """Решающее дерево для классификации (criterion: 'gini' или 'entropy')."""

    def __init__(self, criterion="gini", max_depth=None, min_samples_split=2, min_samples_leaf=1,
                 max_features=None, min_impurity_decrease=0.0, random_state=None):
        self.criterion = criterion
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.min_impurity_decrease = min_impurity_decrease
        self.random_state = random_state

    def fit(self, X, y):
        X, y = validate_data(self, X, y)
        self.classes_, y_idx = np.unique(y, return_inverse=True)
        self._Y = np.eye(len(self.classes_))[y_idx]                 # one-hot кодирование классов
        self._fit_tree(X.astype(float), None)
        del self._Y
        return self

    def _node_stats(self, idx):
        counts = self._Y[idx].sum(axis=0)
        return counts / counts.sum(), float(_impurity_from_counts(counts, self.criterion))

    def _best_split(self, Xn, idx, parent_imp):
        m = Xn.shape[0]
        order = np.argsort(Xn, axis=0, kind="stable")
        Xs = np.take_along_axis(Xn, order, axis=0)
        L = np.cumsum(self._Y[idx][order], axis=0)                  # накопленные счётчики классов слева: (m, k, C)
        total = L[-1]
        lo, hi = self.min_samples_leaf - 1, m - self.min_samples_leaf
        if hi <= lo:
            return None
        Lc = L[lo:hi]
        nl = np.arange(lo + 1, hi + 1)[:, None]                     # размер левой части
        nr = m - nl
        imp_l = _impurity_from_counts(Lc, self.criterion)
        imp_r = _impurity_from_counts(total[None, :, :] - Lc, self.criterion)
        weighted = nl * imp_l + nr * imp_r                          # взвешенная неоднородность после разбиения
        res = self._choose(weighted, Xs, m)
        if res is None:
            return None
        j, thr, w = res
        return j, thr, m * parent_imp - w                           # gain = уменьшение (в единицах «число объектов x неоднородность»)

    def predict_proba(self, X):
        check_is_fitted(self)
        X = validate_data(self, X, reset=False)
        return self.value_[self._apply(X.astype(float))]

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]


class DecisionTreeRegressorOwn(RegressorMixin, _TreeBase):
    """Решающее дерево для регрессии (критерий - дисперсия/MSE: 'squared_error')."""

    def __init__(self, criterion="squared_error", max_depth=None, min_samples_split=2, min_samples_leaf=1,
                 max_features=None, min_impurity_decrease=0.0, random_state=None):
        self.criterion = criterion
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.min_impurity_decrease = min_impurity_decrease
        self.random_state = random_state

    def fit(self, X, y):
        X, y = validate_data(self, X, y, y_numeric=True)
        self._y = y.astype(float)
        self._fit_tree(X.astype(float), None)
        del self._y
        return self

    def _node_stats(self, idx):
        y = self._y[idx]
        return float(y.mean()), float(y.var())

    def _best_split(self, Xn, idx, parent_imp):
        m = Xn.shape[0]
        y = self._y[idx]
        yc = y - y.mean()                                           # центрирование уменьшает ошибки округления
        order = np.argsort(Xn, axis=0, kind="stable")
        Xs = np.take_along_axis(Xn, order, axis=0)
        ys = yc[order]                                              # (m, k)
        cs, cs2 = np.cumsum(ys, axis=0), np.cumsum(ys ** 2, axis=0)
        tot, tot2 = cs[-1], cs2[-1]
        lo, hi = self.min_samples_leaf - 1, m - self.min_samples_leaf
        if hi <= lo:
            return None
        nl = np.arange(lo + 1, hi + 1)[:, None]
        nr = m - nl
        sse_l = cs2[lo:hi] - cs[lo:hi] ** 2 / nl                    # сумма квадратов отклонений слева
        sse_r = (tot2 - cs2[lo:hi]) - (tot - cs[lo:hi]) ** 2 / nr   # и справа
        res = self._choose(sse_l + sse_r, Xs, m)
        if res is None:
            return None
        j, thr, w = res
        return j, thr, m * parent_imp - w

    def predict(self, X):
        check_is_fitted(self)
        X = validate_data(self, X, reset=False)
        return self.value_[self._apply(X.astype(float))]
