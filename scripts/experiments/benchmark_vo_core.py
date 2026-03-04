from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Callable

import numpy as np

# Allow imports when script is launched via:
# `python scripts/experiments/benchmark_vo_core.py`
ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import lib.ransac as ransac
import lib.rejection as rejection


def timed(func: Callable[[], object], repeats: int) -> tuple[float, float]:
    samples = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        func()
        samples.append(time.perf_counter() - t0)
    arr = np.array(samples, dtype=np.float64)
    return float(arr.mean()), float(arr.std())


def make_data(n_points: int, width: int, height: int, seed: int):
    rng = np.random.default_rng(seed)
    q2 = np.empty((n_points, 2), dtype=np.float64)
    q2[:, 0] = rng.integers(0, width, size=n_points)
    q2[:, 1] = rng.integers(0, height, size=n_points)
    d = rng.normal(loc=0.0, scale=2.0, size=(n_points, 2)).astype(np.float64)
    return q2, d


def bench_ransac(d: np.ndarray, inlier_threshold: float, iterations: int, repeats: int):
    if ransac._estimate_foe_cpp is None:
        print("RANSAC C++: модуль не найден, сравнение пропущено")
        return

    py_mean, py_std = timed(
        lambda: ransac._estimate_foe_py(d, inlier_threshold=inlier_threshold, num_iterations=iterations),
        repeats,
    )
    cpp_mean, cpp_std = timed(
        lambda: ransac._estimate_foe_cpp(d, inlier_threshold, iterations),
        repeats,
    )
    speedup = py_mean / cpp_mean if cpp_mean > 0 else float("inf")

    print("\n[RANSAC estimate_foe]")
    print(f"Python: {py_mean*1000:.3f} ms ± {py_std*1000:.3f}")
    print(f"C++   : {cpp_mean*1000:.3f} ms ± {cpp_std*1000:.3f}")
    print(f"Speedup: x{speedup:.2f}")


def bench_inlier_static(
    q2: np.ndarray,
    d: np.ndarray,
    shape: tuple[int, int],
    inlier_threshold: float,
    repeats: int,
):
    if rejection._inlier_static_cpp is None:
        print("inlier_static C++: модуль не найден, сравнение пропущено")
        return

    cpp_fn = rejection._inlier_static_cpp

    py_backup = rejection._inlier_static_cpp
    rejection._inlier_static_cpp = None
    try:
        py_mean, py_std = timed(
            lambda: rejection.inlier_static(q2, d, shape, inlier_threshold),
            repeats,
        )
    finally:
        rejection._inlier_static_cpp = py_backup

    cpp_mean, cpp_std = timed(
        lambda: cpp_fn(q2, d, list(shape), inlier_threshold),
        repeats,
    )
    speedup = py_mean / cpp_mean if cpp_mean > 0 else float("inf")

    print("\n[rejection inlier_static]")
    print(f"Python: {py_mean*1000:.3f} ms ± {py_std*1000:.3f}")
    print(f"C++   : {cpp_mean*1000:.3f} ms ± {cpp_std*1000:.3f}")
    print(f"Speedup: x{speedup:.2f}")


def main():
    parser = argparse.ArgumentParser(description="Benchmark Python vs C++ VO core functions")
    parser.add_argument("--points", type=int, default=5000, help="Количество точек")
    parser.add_argument("--width", type=int, default=1280, help="Ширина кадра")
    parser.add_argument("--height", type=int, default=720, help="Высота кадра")
    parser.add_argument("--iterations", type=int, default=100, help="Итерации RANSAC")
    parser.add_argument("--threshold", type=float, default=3.0, help="Порог inlier")
    parser.add_argument("--repeats", type=int, default=30, help="Повторы замера")
    parser.add_argument("--seed", type=int, default=42, help="Seed генератора")
    args = parser.parse_args()

    q2, d = make_data(args.points, args.width, args.height, args.seed)
    shape = (args.height, args.width)

    print("Benchmark config:")
    print(f"points={args.points}, frame={args.width}x{args.height}, repeats={args.repeats}")
    print(f"ransac_iterations={args.iterations}, threshold={args.threshold}")
    print(f"cpp_available_ransac={ransac._estimate_foe_cpp is not None}")
    print(f"cpp_available_inlier_static={rejection._inlier_static_cpp is not None}")

    bench_ransac(d, args.threshold, args.iterations, args.repeats)
    bench_inlier_static(q2, d, shape, args.threshold, args.repeats)


if __name__ == "__main__":
    main()
