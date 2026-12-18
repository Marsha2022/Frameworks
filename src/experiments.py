"""Метрики, кросс-валидация, проверка гипотез и сравнение результатов (общие для всех лабораторных)."""
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import (accuracy_score, f1_score, mean_absolute_error, precision_score, r2_score,
                             recall_score, roc_auc_score, root_mean_squared_error)
from sklearn.model_selection import cross_validate


# ---------------------------------------------------------------- метрики
def classification_report_dict(y_true, y_pred, y_score):
    """Метрики классификации. Бинарный случай: положительный класс = 1; многоклассовый: макро-усреднение.

    y_score - вероятность положительного класса (бинарный случай) или матрица вероятностей (n, K).
    """
    y_score = np.asarray(y_score)
    multi = y_score.ndim == 2 and y_score.shape[1] > 2
    avg = "macro" if multi else "binary"
    try:
        auc = (roc_auc_score(y_true, y_score, multi_class="ovr", average="macro", labels=list(range(y_score.shape[1])))
               if multi else roc_auc_score(y_true, y_score))
    except ValueError:                                                 # в тесте нет какого-то из классов
        auc = float("nan")
    return {"f1": f1_score(y_true, y_pred, average=avg, zero_division=0),
            "recall": recall_score(y_true, y_pred, average=avg, zero_division=0),
            "precision": precision_score(y_true, y_pred, average=avg, zero_division=0),
            "roc_auc": auc, "accuracy": accuracy_score(y_true, y_pred)}


def regression_report_dict(y_true, y_pred):
    """Метрики регрессии."""
    return {"rmse": root_mean_squared_error(y_true, y_pred), "mae": mean_absolute_error(y_true, y_pred),
            "r2": r2_score(y_true, y_pred)}


def clf_scoring(n_classes):
    """Словарь метрик для кросс-валидации (бинарная классификация или макро-усреднение для нескольких классов)."""
    if n_classes is not None and n_classes > 2:
        return {"f1": "f1_macro", "recall": "recall_macro", "precision": "precision_macro",
                "roc_auc": "roc_auc_ovr", "accuracy": "accuracy"}
    return {"f1": "f1", "recall": "recall", "precision": "precision", "roc_auc": "roc_auc", "accuracy": "accuracy"}


REG_SCORING = {"rmse": "neg_root_mean_squared_error", "mae": "neg_mean_absolute_error", "r2": "r2"}
ERROR_METRICS = ("rmse", "mae")                                        # метрики, где меньше = лучше


# ---------------------------------------------------------------- кросс-валидация и оценка
def cv_summary(estimator, X, y, cv, scoring, primary):
    """Кросс-валидация: среднее и std по всем метрикам (знак у ошибок исправлен). primary - главная метрика."""
    res = cross_validate(estimator, X, y, cv=cv, scoring=scoring, n_jobs=-1)
    out = {}
    for name in scoring:
        vals = res[f"test_{name}"]
        if name in ERROR_METRICS:
            vals = -vals                                               # sklearn хранит ошибки со знаком минус
        out[name] = vals.mean()
        out[name + "_std"] = vals.std()
    out["primary"] = out[primary]
    return out


def eval_clf(model, Xtr, ytr, Xte, yte):
    m = clone(model).fit(Xtr, ytr)
    proba = m.predict_proba(Xte)
    return classification_report_dict(yte, m.predict(Xte), proba[:, 1] if proba.shape[1] == 2 else proba)


def eval_reg(model, Xtr, ytr, Xte, yte):
    m = clone(model).fit(Xtr, ytr)
    return regression_report_dict(yte, m.predict(Xte))


# ---------------------------------------------------------------- проверка гипотез
def run_hypothesis(name, candidates, current, build_fn, model_factory, get_X, y, cv, scoring, primary,
                   lower_is_better=False, show_metrics=None):
    """Проверка одной гипотезы на кросс-валидации (только train!).

    candidates: словарь {название варианта: изменения в конфиге}; пустой словарь {} = «без изменений».
    Принимается вариант с лучшей главной метрикой (при равенстве остаётся более простой - он стоит раньше в списке).
    Возвращает таблицу результатов, новый конфиг и его оценку.
    """
    rows, best_cfg, best_val, best_label = [], current, None, None
    for label, delta in candidates.items():
        cfg = {**current, **delta}
        s = cv_summary(build_fn(model_factory, cfg), get_X(cfg), y, cv, scoring, primary)
        val = s["primary"]
        better = best_val is None or (val < best_val if lower_is_better else val > best_val)
        if better:
            best_cfg, best_val, best_label = cfg, val, label
        metrics = show_metrics or list(scoring)
        rows.append({"гипотеза": name, "вариант": label, **{m: round(s[m], 4) for m in metrics},
                     f"{primary}_std": round(s[primary + "_std"], 4)})
    table = pd.DataFrame(rows)
    table["принят"] = table["вариант"].map(lambda l: "✔" if l == best_label else "")
    return table, best_cfg, best_val


# ---------------------------------------------------------------- сравнение
def compare_results(title, a_test, b_test, a_cv, b_cv, metrics, names=("A", "B")):
    """Таблица сравнения двух моделей по тесту и CV и разница на тесте (B - A)."""
    df = pd.DataFrame({f"{names[0]} (тест)": {m: a_test[m] for m in metrics},
                       f"{names[1]} (тест)": {m: b_test[m] for m in metrics},
                       f"{names[0]} (CV)": {m: a_cv[m] for m in metrics if m in a_cv},
                       f"{names[1]} (CV)": {m: b_cv[m] for m in metrics if m in b_cv}})
    df["Δ тест"] = df[f"{names[1]} (тест)"] - df[f"{names[0]} (тест)"]
    print(title)
    return df.round(4)
