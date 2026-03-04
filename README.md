# Drone Visual Odometry

Проект реализует монокулярную визуальную одометрию для оценки траектории движения по видеозаписи. В репозитории есть GUI для запуска экспериментов, поддержка нескольких наборов данных и визуализация ошибок/траекторий.

## Установка

```bash
git clone git@github.com:ComradeMashkov/drone-visual-odometry.git
cd drone-visual-odometry
python -m venv .venv
# Windows PowerShell
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Запуск

```bash
python -m app.vo_gui
```

После запуска:

1. Выберите один из доступных датасетов в GUI (`Tello` или `KITTI`).
2. При необходимости измените параметры:
   - `Number of Features`
   - `Optical Flow window size`
   - `level of Pyramid`
   - `Number of Iteration`
   - `Inlier Threshold`
3. Нажмите `Start VO`.

## Структура проекта

- `app/vo_gui.py` - графический интерфейс запуска VO.
- `core/visual_odometry.py` - основной пайплайн визуальной одометрии.
- `core/integrate.py` - интеграция/комплексирование с IMU.
- `core/csv_poses.py` - загрузка и обработка ground truth/траекторий.
- `core/plot_param.py` - регрессия/постобработка для графиков ошибок.
- `lib/` - алгоритмические модули (LK, RANSAC, фильтрация инлаеров).
- `cpp/` - C++-модуль ускорения (`pybind11`).
- `scripts/experiments/` - экспериментальные скрипты и бенчмарки.
- `scripts/visualization/` - скрипты для построения иллюстраций/рисунков.
- `data/` - входные датасеты.
- `results/` - выходные графики и результаты экспериментов.

## Полезные скрипты

```bash
# Бенчмарк C++ ускорений
python scripts/experiments/benchmark_vo_core.py

# Анализ чувствительности параметров
python scripts/experiments/run_parameter_sensitivity.py
```

## Галерея результатов

### Основные визуализации

**Карта отклика детектора угловых признаков (тепловая визуализация)**  
![corner_response_heatmap_0177](results/corner_response_heatmap_0177.png)

**Эпиполярная геометрия между двумя положениями камеры**  
![epipolar_geometry_0177_0178](results/epipolar_geometry_0177_0178.png)

**Смещение характерных точек между последовательными кадрами**  
![feature_displacement_0177_0178](results/feature_displacement_0177_0178.png)

**Смещение характерных точек (масштабированные векторы)**  
![feature_displacement_0177_0178_scaled](results/feature_displacement_0177_0178_scaled.png)

**Разделение соответствий на согласованные точки и выбросы**  
![inliers_outliers_0177_0178_single_view](results/inliers_outliers_0177_0178_single_view.png)

**Проверка положительной глубины точек при выборе позы камеры**  
![positive_depth_check_0177_0178_analytic_cv2](results/positive_depth_check_0177_0178_analytic_cv2.png)

**Многоуровневое (пирамидальное) представление изображения**  
![pyramidal_representation](results/pyramidal_representation.png)

**Пирамидальное сопровождение признаков: от грубого уровня к детальному**  
![pyramidal_tracking_0177_0178](results/pyramidal_tracking_0177_0178.png)

**Влияние размера окна сопровождения на область анализа**  
![tracking_window_effect](results/tracking_window_effect.png)

### Графики из GUI

**Сравнение траекторий: визуальная одометрия и ground truth**  
![Figure_1](results/Figure_1.png)

**Ошибки оценки траектории: абсолютная и относительная**  
![Figure_2](results/Figure_2.png)

**Сравнение углового движения (крен, тангаж, рыскание)**  
![Figure_3](results/Figure_3.png)

**Ошибки вращения по осям с линейной аппроксимацией**  
![Figure_4](results/Figure_4.png)

### Анализ чувствительности параметров

**Влияние порога фильтрации соответствий на метрики**  
![plot_inlier_threshold](results/param_sensitivity/plot_inlier_threshold.png)

**Влияние числа итераций сопровождения на метрики**  
![plot_iteration](results/param_sensitivity/plot_iteration.png)

**Влияние числа уровней пирамиды на метрики**  
![plot_level](results/param_sensitivity/plot_level.png)

**Влияние числа признаков на точность и производительность**  
![plot_number_features](results/param_sensitivity/plot_number_features.png)

**Влияние режима обработки сцены (static/dynamic)**  
![plot_static](results/param_sensitivity/plot_static.png)

**Влияние размера окна сопровождения на метрики**  
![plot_wz](results/param_sensitivity/plot_wz.png)
