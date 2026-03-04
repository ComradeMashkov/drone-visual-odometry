import argparse
import csv
import os
import queue
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import matplotlib.pyplot as plt
import numpy as np

# Allow imports when script is launched via:
# `python scripts/experiments/run_parameter_sensitivity.py`
ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from core import visual_odometry


@dataclass
class Params:
    number_features: int = 500
    wz: int = 5
    level: int = 5
    iteration: int = 70
    inlier_threshold: float = 3.0
    static: bool = True


def compute_metrics(gt_path_3d: np.ndarray, est_path_3d: np.ndarray) -> dict[str, float]:
    gt_xyz = gt_path_3d[:, 3:6]
    est_xyz = est_path_3d[:, 3:6]

    # Простое выравнивание по стартовой точке.
    est_xyz = est_xyz - (est_xyz[0] - gt_xyz[0])

    errors = np.linalg.norm(gt_xyz - est_xyz, axis=1)
    rmse = float(np.sqrt(np.mean(np.square(errors))))

    dist_gt = np.zeros(len(gt_xyz), dtype=np.float64)
    if len(gt_xyz) > 1:
        dist_gt[1:] = np.linalg.norm(gt_xyz[1:] - gt_xyz[:-1], axis=1)
        for i in range(1, len(dist_gt)):
            dist_gt[i] += dist_gt[i - 1]
    valid = dist_gt > 1e-9
    valid[0] = False
    err_pct = np.zeros_like(errors)
    err_pct[valid] = 100.0 * errors[valid] / dist_gt[valid]
    rmse_pct = float(np.sqrt(np.mean(np.square(err_pct[valid])))) if np.any(valid) else float("nan")

    return {
        "rmse_m": rmse,
        "rmse_pct": rmse_pct,
        "mean_err_m": float(np.mean(errors)),
    }


def run_single(data_dir: str, p: Params) -> dict[str, Any]:
    q = queue.Queue()
    gt = []
    est = []

    # Отключаем визуализацию OpenCV во время массовых экспериментов.
    old_plot = visual_odometry.plot
    visual_odometry.plot = lambda *args, **kwargs: -1

    t0 = time.perf_counter()
    try:
        visual_odometry.main(
            q,
            data_dir,
            gt,
            est,
            number_features=p.number_features,
            wz=p.wz,
            level=p.level,
            iteration=p.iteration,
            inlier_threshold=p.inlier_threshold,
            static=p.static,
        )
    finally:
        visual_odometry.plot = old_plot
        cv2.destroyAllWindows()
    elapsed = time.perf_counter() - t0

    gt_arr = np.asarray(gt, dtype=np.float64)
    est_arr = np.asarray(est, dtype=np.float64)
    if len(gt_arr) == 0 or len(est_arr) == 0:
        raise RuntimeError("Алгоритм не вернул траекторию (пустой результат).")

    m = compute_metrics(gt_arr, est_arr)
    frames = len(est_arr)
    fps = frames / elapsed if elapsed > 0 else float("nan")

    # Средняя мгновенная скорость из очереди (если доступна).
    q_speeds = []
    while not q.empty():
        item = q.get_nowait()
        if len(item) >= 3:
            q_speeds.append(float(item[2]))
    fps_queue_mean = float(np.mean(q_speeds)) if q_speeds else float("nan")

    out = {
        "number_features": p.number_features,
        "window_size": p.wz,
        "pyramid_levels": p.level,
        "iterations": p.iteration,
        "inlier_threshold": p.inlier_threshold,
        "static": int(p.static),
        "rmse_m": m["rmse_m"],
        "rmse_pct": m["rmse_pct"],
        "mean_err_m": m["mean_err_m"],
        "fps": fps,
        "fps_queue_mean": fps_queue_mean,
        "frames": frames,
        "elapsed_s": elapsed,
    }
    return out


def save_csv(rows: list[dict[str, Any]], csv_path: str) -> None:
    if not rows:
        return
    os.makedirs(os.path.dirname(csv_path) or ".", exist_ok=True)
    keys = list(rows[0].keys())
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow(r)


def plot_one_param(rows: list[dict[str, Any]], x_key: str, title: str, out_path: str) -> None:
    x = [r[x_key] for r in rows]
    rmse = [r["rmse_m"] for r in rows]
    fps = [r["fps"] for r in rows]

    fig, ax1 = plt.subplots(figsize=(8.0, 4.3))
    ax1.plot(x, rmse, marker="o", color="#d62728", label="СКО, м")
    ax1.set_xlabel("Значение параметра")
    ax1.set_ylabel("СКО, м", color="#d62728")
    ax1.tick_params(axis="y", labelcolor="#d62728")
    ax1.grid(alpha=0.25)

    ax2 = ax1.twinx()
    ax2.plot(x, fps, marker="s", color="#1f77b4", label="Скорость, кадр/с")
    ax2.set_ylabel("Скорость, кадр/с", color="#1f77b4")
    ax2.tick_params(axis="y", labelcolor="#1f77b4")

    fig.suptitle(title)
    fig.tight_layout()
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def run_sweep(data_dir: str, output_dir: str, runs_per_point: int = 1) -> None:
    base = Params()
    os.makedirs(output_dir, exist_ok=True)

    sweeps = [
        ("number_features", [100, 300, 500, 750]),
        ("wz", [3, 5, 7, 9]),
        ("level", [2, 3, 4, 5, 6]),
        ("iteration", [20, 40, 70, 100]),
        ("inlier_threshold", [1.5, 2.0, 3.0, 4.0, 5.0]),
        ("static", [True, False]),
    ]

    all_rows: list[dict[str, Any]] = []
    for param_name, values in sweeps:
        sweep_rows = []
        print(f"\n=== Sweep: {param_name} ===")
        for v in values:
            for rep in range(runs_per_point):
                p = Params(**base.__dict__)
                setattr(p, param_name, v)
                row = run_single(data_dir, p)
                row["sweep_param"] = param_name
                row["sweep_value"] = v
                row["repeat"] = rep
                sweep_rows.append(row)
                all_rows.append(row)
                print(
                    f"{param_name}={v} rep={rep} | RMSE={row['rmse_m']:.4f} m | "
                    f"%RMSE={row['rmse_pct']:.2f}% | FPS={row['fps']:.2f}"
                )

        save_csv(sweep_rows, os.path.join(output_dir, f"sweep_{param_name}.csv"))

        # Для графика берем среднее по повторам.
        grouped = {}
        for r in sweep_rows:
            key = r["sweep_value"]
            grouped.setdefault(key, []).append(r)
        mean_rows = []
        for key in values:
            g = grouped[key]
            m = dict(g[0])
            m["rmse_m"] = float(np.mean([x["rmse_m"] for x in g]))
            m["fps"] = float(np.mean([x["fps"] for x in g]))
            mean_rows.append(m)

        ru_param = {
            "number_features": "число признаков",
            "wz": "размер окна сопровождения",
            "level": "число уровней пирамиды",
            "iteration": "число итераций сопровождения",
            "inlier_threshold": "порог фильтрации соответствий",
            "static": "режим STATIC",
        }.get(param_name, param_name)
        plot_title = f"Чувствительность к параметру: {ru_param}"
        if param_name == "number_features":
            plot_title = "Влияние числа признаков на точность оценки траектории"
        plot_one_param(
            mean_rows,
            "sweep_value",
            plot_title,
            os.path.join(output_dir, f"plot_{param_name}.png"),
        )

    save_csv(all_rows, os.path.join(output_dir, "all_sweeps.csv"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=(
            "Серия экспериментов чувствительности параметров VO: "
            "меняется один параметр, остальные фиксированы."
        )
    )
    parser.add_argument(
        "--data-dir",
        default=r"Z:\dev\practice_2\data\Tello_dataset\line",
        help="Путь к датасету",
    )
    parser.add_argument(
        "--out-dir",
        default=r"Z:\dev\practice_2\results\param_sensitivity",
        help="Папка для CSV и графиков",
    )
    parser.add_argument(
        "--runs-per-point",
        type=int,
        default=1,
        help="Количество повторов на одну точку параметра",
    )
    args = parser.parse_args()

    run_sweep(args.data_dir, args.out_dir, runs_per_point=args.runs_per_point)
