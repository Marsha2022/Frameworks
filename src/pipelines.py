"""Сборка пайплайнов и фабрики моделей (sklearn и собственные) для всех лабораторных.

Конфиг (cfg) - словарь настроек; один и тот же конфиг собирает пайплайн и для sklearn-модели, и для собственной.
Ключи подготовки данных: impute, clip, scaler, poly, pca, kbest; цели (регрессия): cap, ytrans.
Ключи моделей: k, weights, p (KNN); C (логистическая); alpha (линейная); criterion, max_depth,
min_samples_split, min_samples_leaf (деревья).
"""
from functools import partial

import numpy as np
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import (GradientBoostingClassifier, GradientBoostingRegressor, RandomForestClassifier,
                              RandomForestRegressor)
from sklearn.decomposition import PCA
from sklearn.feature_selection import SelectKBest, f_classif, f_regression
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
from sklearn.multiclass import OneVsRestClassifier
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, PolynomialFeatures, PowerTransformer, StandardScaler
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from .boosting import GradientBoostingClassifierOwn, GradientBoostingRegressorOwn
from .features import QuantileClipper
from .forest import RandomForestClassifierOwn, RandomForestRegressorOwn
from .knn import KNNClassifier, KNNRegressor
from .linear import LinearRegressionOwn, LogisticRegressionOwn
from .tree import DecisionTreeClassifierOwn, DecisionTreeRegressorOwn

SCALERS = {"none": None, "standard": StandardScaler, "minmax": MinMaxScaler, "power": PowerTransformer}


# ---------------------------------------------------------------- фабрики моделей
def sk_knn_clf(cfg):
    return KNeighborsClassifier(n_neighbors=cfg.get("k", 5), weights=cfg.get("weights", "uniform"), p=cfg.get("p", 2))


def own_knn_clf(cfg):
    return KNNClassifier(n_neighbors=cfg.get("k", 5), weights=cfg.get("weights", "uniform"), p=cfg.get("p", 2))


def sk_knn_reg(cfg):
    return KNeighborsRegressor(n_neighbors=cfg.get("k", 5), weights=cfg.get("weights", "uniform"), p=cfg.get("p", 2))


def own_knn_reg(cfg):
    return KNNRegressor(n_neighbors=cfg.get("k", 5), weights=cfg.get("weights", "uniform"), p=cfg.get("p", 2))


def sk_logreg(cfg):
    """LogisticRegression из sklearn (max_iter велик, чтобы оптимизатор гарантированно сошёлся).

    Для более чем двух классов (cfg["ovr"]=True) используется one-vs-rest - так же, как в собственной реализации.
    """
    model = LogisticRegression(C=cfg.get("C", 1.0), max_iter=5000)
    return OneVsRestClassifier(model) if cfg.get("ovr") else model


def own_logreg(cfg):
    return LogisticRegressionOwn(C=cfg.get("C", 1.0))


def sk_linreg(cfg):
    """alpha = 0 -> обычная линейная регрессия (OLS), alpha > 0 -> Ridge."""
    a = cfg.get("alpha", 0.0)
    return Ridge(alpha=a) if a > 0 else LinearRegression()


def own_linreg(cfg):
    return LinearRegressionOwn(alpha=cfg.get("alpha", 0.0))


def _tree_params(cfg):
    return dict(max_depth=cfg.get("max_depth"), min_samples_split=cfg.get("min_samples_split", 2),
                min_samples_leaf=cfg.get("min_samples_leaf", 1), random_state=42)


def sk_tree_clf(cfg):
    return DecisionTreeClassifier(criterion=cfg.get("criterion", "gini"), **_tree_params(cfg))


def own_tree_clf(cfg):
    return DecisionTreeClassifierOwn(criterion=cfg.get("criterion", "gini"), **_tree_params(cfg))


def sk_tree_reg(cfg):
    return DecisionTreeRegressor(**_tree_params(cfg))


def own_tree_reg(cfg):
    return DecisionTreeRegressorOwn(**_tree_params(cfg))


def _forest_params(cfg):
    return dict(n_estimators=cfg.get("n_estimators", 100), max_depth=cfg.get("max_depth"),
                min_samples_split=cfg.get("min_samples_split", 2), min_samples_leaf=cfg.get("min_samples_leaf", 1),
                random_state=42)


def sk_rf_clf(cfg):
    return RandomForestClassifier(criterion=cfg.get("criterion", "gini"), max_features=cfg.get("max_features", "sqrt"),
                                  n_jobs=1, **_forest_params(cfg))


def own_rf_clf(cfg):
    return RandomForestClassifierOwn(criterion=cfg.get("criterion", "gini"), max_features=cfg.get("max_features", "sqrt"),
                                     n_jobs=1, **_forest_params(cfg))


def sk_rf_reg(cfg):
    return RandomForestRegressor(max_features=cfg.get("max_features", 1.0), n_jobs=1, **_forest_params(cfg))


def own_rf_reg(cfg):
    return RandomForestRegressorOwn(max_features=cfg.get("max_features", 1.0), n_jobs=1, **_forest_params(cfg))


def _boost_params(cfg):
    return dict(n_estimators=cfg.get("n_estimators", 100), learning_rate=cfg.get("learning_rate", 0.1),
                max_depth=cfg.get("max_depth", 3), min_samples_split=cfg.get("min_samples_split", 2),
                min_samples_leaf=cfg.get("min_samples_leaf", 1), subsample=cfg.get("subsample", 1.0),
                max_features=cfg.get("max_features"), random_state=42)


def sk_gb_clf(cfg):
    return GradientBoostingClassifier(**_boost_params(cfg))


def own_gb_clf(cfg):
    return GradientBoostingClassifierOwn(**_boost_params(cfg))


def sk_gb_reg(cfg):
    return GradientBoostingRegressor(**_boost_params(cfg))


def own_gb_reg(cfg):
    return GradientBoostingRegressorOwn(**_boost_params(cfg))


# ---------------------------------------------------------------- сборка пайплайнов
def _prep_steps(cfg, selector):
    """Общие шаги подготовки признаков: пропуски -> выбросы -> масштабирование -> полином -> PCA / отбор признаков."""
    steps = []
    if cfg.get("impute"):
        steps.append(("imputer", SimpleImputer(strategy="median")))
    if cfg.get("clip"):
        steps.append(("clip", QuantileClipper(q=cfg["clip"])))
    if SCALERS[cfg.get("scaler", "none")] is not None:
        steps.append(("scaler", SCALERS[cfg["scaler"]]()))
    if cfg.get("poly"):
        steps.append(("poly", PolynomialFeatures(degree=cfg["poly"], include_bias=False)))
    if cfg.get("pca"):
        steps.append(("pca", PCA(n_components=cfg["pca"], random_state=42)))
    if cfg.get("kbest"):
        steps.append(("kbest", SelectKBest(selector, k=cfg["kbest"])))
    return steps


def build_clf_pipeline(factory, cfg):
    """Пайплайн классификации: подготовка признаков по cfg + модель, созданная фабрикой."""
    return Pipeline(_prep_steps(cfg, f_classif) + [("model", factory(cfg))])


def _clip_target(y, cap):
    return np.minimum(y, cap)


def _identity(y):
    return y


def build_reg_pipeline(factory, cfg):
    """Пайплайн регрессии; опционально обучение на преобразованной цели: ограничение сверху (cap) или log1p."""
    pipe = Pipeline(_prep_steps(cfg, f_regression) + [("model", factory(cfg))])
    if cfg.get("cap") is not None:
        return TransformedTargetRegressor(regressor=pipe, func=partial(_clip_target, cap=cfg["cap"]),
                                          inverse_func=_identity, check_inverse=False)
    if cfg.get("ytrans") == "log1p":
        return TransformedTargetRegressor(regressor=pipe, func=np.log1p, inverse_func=np.expm1, check_inverse=False)
    return pipe


def target_prefix(cfg):
    """Префикс имён параметров в GridSearchCV: при преобразовании цели модель обёрнута в TransformedTargetRegressor."""
    return "regressor__" if (cfg.get("cap") is not None or cfg.get("ytrans")) else ""


def tree_stats(fitted):
    """Размер обученного дерева (sklearn или собственного), в том числе внутри Pipeline / TransformedTargetRegressor."""
    m = fitted
    if hasattr(m, "regressor_"):
        m = m.regressor_
    if hasattr(m, "steps"):
        m = m.steps[-1][1]
    if hasattr(m, "tree_"):
        return {"узлов": m.tree_.node_count, "листьев": m.get_n_leaves(), "глубина": m.get_depth()}
    return {"узлов": m.node_count_, "листьев": m.n_leaves_, "глубина": m.depth_}
