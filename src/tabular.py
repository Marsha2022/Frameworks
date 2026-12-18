"""Загрузка и подготовка табличных данных (Kaggle) с автоматическим определением ролей столбцов.

Датасеты:
  clf - Gas Turbine Engine Fault Detection (классификация неисправностей),
  reg - Industrial Machine Predictive Maintenance (регрессия, остаточный ресурс).
Роли столбцов (целевая переменная, группа/машина, время) определяются по названиям и типам, но их всегда можно
задать вручную в конфигурации ноутбука. Результат определения печатается, чтобы его можно было проверить.
"""
import glob
import os
import re
import shutil

import numpy as np
import pandas as pd
from sklearn.model_selection import (GroupKFold, GroupShuffleSplit, KFold, RepeatedStratifiedKFold,
                                     StratifiedKFold, TimeSeriesSplit, train_test_split)

from .features import add_rolling_features

SEED = 42
SLUGS = {"clf": "ziya07/gas-turbine-engine-fault-detection-dataset",
         "reg": "tatheerabbas/industrial-machine-predictive-maintenance"}

_CLF_TARGET_NAMES = ["fault", "fault_label", "fault_type", "fault_condition", "label", "target", "class",
                     "condition", "status", "failure", "anomaly"]
_REG_TARGET_HINTS = ["rul", "remaining", "useful", "ttf", "time_to_fail", "time_to_failure", "life", "days_to",
                     "hours_to", "cycles_to"]
_GROUP_TOKENS = {"machine", "unit", "engine", "asset", "equipment", "device", "turbine", "id"}
_TIME_TOKENS = {"time", "date", "timestamp", "datetime"}
_STRONG_LEAK = ["rul", "remaining", "fail", "fault", "label", "status", "anomaly", "ttf"]   # исход/метка - исключаем автоматически
_WEAK_LEAK = ["maint", "life", "repair"]                                                    # только предупреждаем


# ---------------------------------------------------------------- загрузка
def _find_csvs(folder):
    return sorted(glob.glob(os.path.join(folder, "**", "*.csv"), recursive=True))


def load_table(key, data_dir="data", filename=None, slug=None):
    """Читает CSV: сначала ищет локально (data/<key>/ или data/<key>.csv), иначе скачивает с Kaggle через kagglehub."""
    slug = slug or SLUGS[key]
    folder = os.path.join(data_dir, key)
    csvs = _find_csvs(folder) if os.path.isdir(folder) else []
    if not csvs and os.path.exists(os.path.join(data_dir, f"{key}.csv")):
        csvs = [os.path.join(data_dir, f"{key}.csv")]
    if not csvs:
        import kagglehub                                              # pip install kagglehub
        downloaded = kagglehub.dataset_download(slug)
        os.makedirs(folder, exist_ok=True)
        for f in _find_csvs(downloaded):
            shutil.copy(f, folder)
        csvs = _find_csvs(folder)
    if not csvs:
        raise FileNotFoundError(f"CSV не найден: положите файл в {folder}/ или data/{key}.csv")
    if filename:
        chosen = [c for c in csvs if os.path.basename(c) == filename]
        if not chosen:
            raise FileNotFoundError(f"{filename} не найден среди {[os.path.basename(c) for c in csvs]}")
        path = chosen[0]
    else:
        path = max(csvs, key=os.path.getsize)                         # при нескольких файлах берём самый большой
    return pd.read_csv(path), path, [os.path.basename(c) for c in csvs]


def profile(df, n_head=3):
    """Краткий профиль таблицы для проверки определения ролей столбцов."""
    info = pd.DataFrame({"тип": df.dtypes.astype(str), "пропусков": df.isna().sum(), "уникальных": df.nunique()})
    print("Размер:", df.shape)
    print(info.to_string())
    print(df.head(n_head).T.to_string())


# ---------------------------------------------------------------- определение ролей столбцов
def _tokens(name):
    return set(re.findall(r"[a-z0-9]+", str(name).lower()))


def detect_target(df, task, target=None):
    if target:
        return target
    cols = list(df.columns)
    if task == "clf":
        low = {c: str(c).lower().strip().replace(" ", "_") for c in cols}
        for name in _CLF_TARGET_NAMES:                                # точные совпадения по приоритету
            for c in cols:
                if low[c] == name and df[c].nunique() <= 20:
                    return c
        for c in cols:                                                # частичные совпадения
            if any(h in low[c] for h in _CLF_TARGET_NAMES) and df[c].nunique() <= 20:
                return c
        if df[cols[-1]].nunique() <= 20:
            return cols[-1]
        raise ValueError("Не удалось определить целевую переменную: задайте CLF['target'] в конфигурации")
    for c in cols:                                                    # регрессия: числовой столбец с «RUL»-подобным именем
        if pd.api.types.is_numeric_dtype(df[c]) and df[c].nunique() > 20 and \
                any(h in str(c).lower().replace(" ", "_") for h in _REG_TARGET_HINTS):
            return c
    raise ValueError("Не удалось определить целевую переменную: задайте REG['target'] в конфигурации")


def detect_time(df, exclude, time=None):
    if time:
        return time
    for c in df.columns:
        if c in exclude or not (_tokens(c) & _TIME_TOKENS):
            continue
        if pd.api.types.is_datetime64_any_dtype(df[c]):
            return c
        if not pd.api.types.is_numeric_dtype(df[c]):                   # строковый столбец: пробуем разобрать как дату
            parsed = pd.to_datetime(df[c], errors="coerce")
            if parsed.notna().mean() > 0.95:
                return c
    return None


def detect_group(df, exclude, group=None):
    """Возвращает (столбец-группа, список столбцов-идентификаторов строк, которые нужно удалить)."""
    if group:
        return group, []
    found, row_ids = None, []
    for c in df.columns:
        if c in exclude or not (_tokens(c) & _GROUP_TOKENS):
            continue
        k = df[c].nunique()
        if k == len(df):
            row_ids.append(c)                                         # уникальный идентификатор строки
        elif 2 <= k <= len(df) // 5 and found is None:
            found = c                                                 # повторяющийся идентификатор машины/двигателя
    return found, row_ids


# ---------------------------------------------------------------- подготовка выборок
def prepare_table(task, df, target=None, group=None, time=None, drop=(), keep=(), positive_label=None,
                  test_size=0.2, windows=(5, 10, 20), seed=SEED, verbose=True):
    """Формирует признаки, целевую переменную, разбиение train/test и схему кросс-валидации."""
    df = df.copy()
    target = detect_target(df, task, target)
    time_c = detect_time(df, {target}, time)
    group_c, row_ids = detect_group(df, {target, time_c}, group)
    sort_cols = [c for c in (group_c, time_c) if c]
    if time_c is not None and not pd.api.types.is_numeric_dtype(df[time_c]):
        df[time_c] = pd.to_datetime(df[time_c], errors="coerce")
    if sort_cols:
        df = df.sort_values(sort_cols, kind="stable")                 # порядок: машина, затем время
    df = df.reset_index(drop=True)
    notes = []

    # ----- целевая переменная
    if task == "clf":
        raw = df[target]
        classes = sorted([v.item() if hasattr(v, "item") else v for v in raw.dropna().unique()],
                         key=lambda v: (str(type(v)), v))
        if positive_label is not None and len(classes) == 2:
            classes = [c for c in classes if c != positive_label] + [positive_label]   # положительный класс - последний
        y = raw.map({c: i for i, c in enumerate(classes)}).values.astype(int)
        class_map = {i: c for i, c in enumerate(classes)}
    else:
        y = pd.to_numeric(df[target], errors="coerce").values.astype(float)
        classes, class_map = None, None

    # ----- признаки
    skip = {target, group_c, time_c, *row_ids, *drop}
    skip.discard(None)
    # столбцы, похожие на исход или метку (fault/failure/RUL и т.п.), - вероятная утечка целевой переменной: исключаем (keep - исключения)
    auto_drop = [c for c in df.columns if c not in skip and any(h in str(c).lower() for h in _STRONG_LEAK) and c not in keep]
    skip |= set(auto_drop)
    num_cols = [c for c in df.columns if c not in skip and pd.api.types.is_numeric_dtype(df[c])]
    cat_cols = [c for c in df.columns if c not in skip and c not in num_cols and df[c].nunique() <= 15]
    dropped_other = [c for c in df.columns if c not in skip and c not in num_cols and c not in cat_cols]
    feats = df[num_cols].astype(float)
    if cat_cols:
        feats = pd.concat([feats, pd.get_dummies(df[cat_cols].astype(str), prefix=cat_cols, dtype=float)], axis=1)
    const = [c for c in feats.columns if feats[c].nunique(dropna=True) <= 1]
    if const:
        feats = feats.drop(columns=const)
    valid = ~np.isnan(y) if task == "reg" else np.ones(len(df), dtype=bool)
    if not valid.all():
        notes.append(f"удалено строк с пропуском в целевой переменной: {(~valid).sum()}")
    leak = [c for c in df.columns if c not in skip and c != target and any(h in str(c).lower() for h in _WEAK_LEAK)]

    # ----- варианты признаков: базовый + скользящие средние (если есть временной порядок)
    variants = {"base": feats}
    if time_c is not None:
        groups_arr = df[group_c].values if group_c else None
        for w in windows:
            variants[f"ma{w}"] = add_rolling_features(feats, num_cols, w, groups_arr)
    keep = np.where(valid)[0]
    variants = {k: v.iloc[keep].reset_index(drop=True) for k, v in variants.items()}
    y = y[keep]
    groups_all = df[group_c].values[keep] if group_c else None
    n = len(y)

    # ----- разбиение train/test и кросс-валидация
    if group_c:                                                       # тест - целые машины, не встречавшиеся в обучении
        gss = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
        tr, te = next(gss.split(np.zeros(n), y, groups_all))
        cv = list(GroupKFold(n_splits=5).split(np.zeros(len(tr)), y[tr], groups_all[tr]))
        split_desc = f"по группам «{group_c}» (тестовые {group_c} не участвуют в обучении); CV: GroupKFold(5)"
    elif task == "reg" and time_c:                                    # хронологическое разбиение
        cut = int(n * (1 - test_size))
        tr, te = np.arange(cut), np.arange(cut, n)
        cv = list(TimeSeriesSplit(n_splits=5).split(np.zeros(len(tr))))
        split_desc = f"хронологическое (последние {int(test_size * 100)}% по «{time_c}»); CV: TimeSeriesSplit(5)"
    elif task == "clf":
        tr, te = train_test_split(np.arange(n), test_size=test_size, stratify=y, random_state=seed)
        if len(tr) <= 3000:
            cv = list(RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=seed).split(np.zeros(len(tr)), y[tr]))
            split_desc = "стратифицированное 80/20; CV: RepeatedStratifiedKFold(5x3)"
        else:
            cv = list(StratifiedKFold(n_splits=5, shuffle=True, random_state=seed).split(np.zeros(len(tr)), y[tr]))
            split_desc = "стратифицированное 80/20; CV: StratifiedKFold(5)"
        if time_c:
            notes.append(f"есть столбец времени «{time_c}», но строки считаются независимыми снимками (случайное разбиение)")
    else:
        tr, te = train_test_split(np.arange(n), test_size=test_size, random_state=seed)
        cv = list(KFold(n_splits=5, shuffle=True, random_state=seed).split(np.zeros(len(tr))))
        split_desc = "случайное 80/20; CV: KFold(5)"
    tr, te = np.sort(tr), np.sort(te)
    if group_c is None and time_c is None and task == "reg":
        notes.append("столбцов машины/времени не найдено: строки считаются независимыми (при необходимости задайте REG['group'] / REG['time'])")

    D = {"task": task, "target": target, "group": group_c, "time": time_c, "row_ids": row_ids, "dropped_const": const,
         "dropped_other": dropped_other, "categorical": cat_cols, "leak_candidates": leak, "auto_dropped": auto_drop,
         "classes": classes, "class_map": class_map, "n_classes": len(classes) if classes else None,
         "has_nan": bool(feats.isna().any().any()), "split_desc": split_desc, "notes": notes,
         "variants": {k: (v.iloc[tr].reset_index(drop=True), v.iloc[te].reset_index(drop=True)) for k, v in variants.items()},
         "y_train": y[tr], "y_test": y[te], "cv": cv,
         "groups_train": groups_all[tr] if group_c else None, "feature_names": list(feats.columns)}
    if verbose:
        summarize(D)
    return D


def summarize(D):
    """Печатает, как были определены роли столбцов и как устроено разбиение (для проверки пользователем)."""
    print(f"Задача: {'классификация' if D['task'] == 'clf' else 'регрессия'}")
    print(f"Целевая переменная : {D['target']}")
    print(f"Столбец группы     : {D['group']} | столбец времени: {D['time']}")
    print(f"Признаков: {len(D['feature_names'])} | train: {len(D['y_train'])} | test: {len(D['y_test'])}")
    print(f"Разбиение          : {D['split_desc']}")
    if D["task"] == "clf":
        counts = pd.Series(D["y_train"]).value_counts(normalize=True).sort_index()
        print("Классы (индекс -> метка, доля в train):", {i: (D["class_map"][i], round(float(counts.get(i, 0)), 3)) for i in D["class_map"]})
        if D["n_classes"] == 2:
            print("Положительный класс:", D["class_map"][1])
    else:
        print("Цель в train: mean=%.3f std=%.3f min=%.3f max=%.3f" % (D["y_train"].mean(), D["y_train"].std(),
                                                                  D["y_train"].min(), D["y_train"].max()))
    for key, label in (("auto_dropped", "исключены как вероятная утечка цели (чтобы оставить столбец, добавьте его в keep)"),
                       ("row_ids", "удалены идентификаторы строк"), ("dropped_const", "удалены константные признаки"),
                       ("dropped_other", "пропущены нечисловые столбцы"), ("categorical", "закодированы one-hot")):
        if D[key]:
            print(f"{label}: {D[key]}")
    if D["leak_candidates"]:
        print("ВНИМАНИЕ, возможная утечка целевой переменной (проверьте смысл столбцов; лишние добавьте в drop):",
              D["leak_candidates"])
    for note in D["notes"]:
        print("Примечание:", note)
