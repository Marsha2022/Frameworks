"""Собственные реализации линейной (Ridge/OLS) и логистической регрессии (ЛР2).

Обе модели совместимы с sklearn (BaseEstimator), поэтому подставляются в Pipeline / cross_validate.
Свободный член (intercept) не регуляризуется — как и в sklearn.
"""
import numpy as np
from scipy.special import expit
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin
from sklearn.utils.validation import check_is_fitted, validate_data


class LinearRegressionOwn(RegressorMixin, BaseEstimator):
    """Линейная регрессия с L2-регуляризацией: минимизирует ||y - Xw - b||^2 + alpha*||w||^2.

    solver="closed" - аналитическое решение (нормальные уравнения; lstsq при alpha=0, что устойчиво
                      к мультиколлинеарности); solver="gd" - градиентный спуск.
    alpha=0 соответствует обычному методу наименьших квадратов (OLS).
    """

    def __init__(self, alpha=0.0, fit_intercept=True, solver="closed", lr=0.01, max_iter=5000, tol=1e-9):
        self.alpha = alpha
        self.fit_intercept = fit_intercept
        self.solver = solver
        self.lr = lr
        self.max_iter = max_iter
        self.tol = tol

    def fit(self, X, y):
        X, y = validate_data(self, X, y, y_numeric=True)
        X, y = X.astype(float), y.astype(float)
        n, d = X.shape
        # центрирование данных позволяет не регуляризовать свободный член
        x_mean = X.mean(axis=0) if self.fit_intercept else np.zeros(d)
        y_mean = y.mean() if self.fit_intercept else 0.0
        Xc, yc = X - x_mean, y - y_mean
        self.loss_history_ = []
        if self.solver == "closed":
            if self.alpha > 0:
                w = np.linalg.solve(Xc.T @ Xc + self.alpha * np.eye(d), Xc.T @ yc)  # (X'X + aI) w = X'y
            else:
                w = np.linalg.lstsq(Xc, yc, rcond=None)[0]                         # МНК, устойчивый к вырожденности
        elif self.solver == "gd":
            w = np.zeros(d)
            for _ in range(self.max_iter):
                r = Xc @ w - yc
                self.loss_history_.append((r @ r + self.alpha * w @ w) / (2 * n))
                grad = (Xc.T @ r + self.alpha * w) / n                              # градиент функции потерь
                if np.max(np.abs(grad)) < self.tol:
                    break
                w -= self.lr * grad
        else:
            raise ValueError("solver должен быть 'closed' или 'gd'")
        self.coef_ = w
        self.intercept_ = y_mean - x_mean @ w
        return self

    def predict(self, X):
        check_is_fitted(self)
        X = validate_data(self, X, reset=False)
        return X @ self.coef_ + self.intercept_


class LogisticRegressionOwn(ClassifierMixin, BaseEstimator):
    """Логистическая регрессия с L2-регуляризацией (бинарная; для >2 классов - стратегия one-vs-rest).

    Минимизируется та же функция, что в sklearn:  C * sum(logloss) + 0.5 * ||w||^2  (делённая на C*n).
    solver="newton" - метод Ньютона (IRLS) с подбором шага; solver="gd" - обычный градиентный спуск.
    """

    def __init__(self, C=1.0, solver="newton", lr=0.1, max_iter=100, tol=1e-8):
        self.C = C
        self.solver = solver
        self.lr = lr
        self.max_iter = max_iter
        self.tol = tol

    def _loss(self, theta, Xa, y, lam):
        z = Xa @ theta
        # логистические потери в устойчивой форме: log(1 + e^z) - y*z, плюс L2-штраф без свободного члена
        return np.mean(np.logaddexp(0.0, z) - y * z) + 0.5 * np.sum(lam * theta ** 2)

    def _fit_binary(self, X, y01):
        """Обучение одной бинарной модели; возвращает вектор параметров (b, w) и историю потерь."""
        n, d = X.shape
        Xa = np.hstack([np.ones((n, 1)), X])                       # добавляем столбец единиц для свободного члена
        lam = np.r_[0.0, np.full(d, 1.0 / (self.C * n))]           # коэффициенты L2-штрафа (для b - ноль)
        theta = np.zeros(d + 1)
        loss = self._loss(theta, Xa, y01, lam)
        history = [loss]
        for _ in range(self.max_iter):
            p = expit(Xa @ theta)
            grad = Xa.T @ (p - y01) / n + lam * theta
            if np.max(np.abs(grad)) < self.tol:
                break
            if self.solver == "newton":
                H = (Xa.T * (p * (1 - p))) @ Xa / n + np.diag(lam) + 1e-10 * np.eye(d + 1)  # гессиан
                step = np.linalg.solve(H, grad)
                t = 1.0
                while t > 1e-12:                                    # backtracking: шаг, гарантирующий убывание потерь
                    new = theta - t * step
                    new_loss = self._loss(new, Xa, y01, lam)
                    if new_loss <= loss - 1e-4 * t * (grad @ step):
                        break
                    t /= 2
                theta, loss = new, new_loss
            elif self.solver == "gd":
                theta = theta - self.lr * grad
                loss = self._loss(theta, Xa, y01, lam)
            else:
                raise ValueError("solver должен быть 'newton' или 'gd'")
            history.append(loss)
        return theta, history

    def fit(self, X, y):
        X, y = validate_data(self, X, y)
        X = X.astype(float)
        self.classes_ = np.unique(y)
        K = len(self.classes_)
        if K < 2:
            raise ValueError("нужно минимум 2 класса")
        if K == 2:
            theta, self.loss_history_ = self._fit_binary(X, (y == self.classes_[1]).astype(float))
            self.intercept_, self.coef_ = theta[0], theta[1:]
        else:                                                       # one-vs-rest: по одной бинарной модели на класс
            fits = [self._fit_binary(X, (y == c).astype(float)) for c in self.classes_]
            self.intercept_ = np.array([f[0][0] for f in fits])
            self.coef_ = np.vstack([f[0][1:] for f in fits])
            self.loss_history_ = [f[1] for f in fits]
        return self

    def decision_function(self, X):
        check_is_fitted(self)
        X = validate_data(self, X, reset=False)
        if len(self.classes_) == 2:
            return X @ self.coef_ + self.intercept_
        return X @ self.coef_.T + self.intercept_

    def predict_proba(self, X):
        z = self.decision_function(X)
        if len(self.classes_) == 2:
            p1 = expit(z)
            return np.column_stack([1 - p1, p1])
        p = expit(z)
        return p / p.sum(axis=1, keepdims=True)                     # нормировка вероятностей one-vs-rest

    def predict(self, X):
        z = self.decision_function(X)
        if len(self.classes_) == 2:
            return self.classes_[(z > 0).astype(int)]
        return self.classes_[np.argmax(z, axis=1)]
