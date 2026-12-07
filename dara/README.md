# Данные

Файлы данных в репозиторий не включены. Два датасета с Kaggle:

| Задача | Датасет | Папка |
|---|---|---|
| Классификация | Gas Turbine Engine Fault Detection — https://www.kaggle.com/datasets/ziya07/gas-turbine-engine-fault-detection-dataset | `data/clf/` |
| Регрессия | Industrial Machine Predictive Maintenance (syn) — https://www.kaggle.com/datasets/tatheerabbas/industrial-machine-predictive-maintenance | `data/reg/` |

## Автоматическая загрузка
Ноутбуки сами скачивают датасеты через `kagglehub` (`pip install kagglehub`) и копируют CSV в `data/clf/` и `data/reg/`.
В Google Colab это работает без дополнительной настройки для публичных датасетов; если потребуется вход, настройте токен Kaggle.

## Ручная загрузка
Скачайте CSV со страницы датасета (кнопка Download) и положите в соответствующую папку (`data/clf/…csv`, `data/reg/…csv`)
либо назовите файлы `data/clf.csv` и `data/reg.csv`. Если в архиве несколько CSV, задайте имя нужного файла в конфигурации
ноутбука (`CLF["filename"]`, `REG["filename"]`).

## Роли столбцов
Целевая переменная, столбец машины (группы) и время определяются автоматически по названиям и типам и печатаются при загрузке.
Если определение неверно, задайте значения вручную в ячейке конфигурации (`target`, `group`, `time`, `drop`, `keep`).
Столбцы, похожие на исход или метку (fault, failure, RUL и т.п.), автоматически исключаются из признаков как вероятная утечка цели.
