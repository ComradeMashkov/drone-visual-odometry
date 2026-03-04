import argparse
import os

import cv2
import numpy as np


def pick_feature(gray: np.ndarray):
    pts = cv2.goodFeaturesToTrack(gray, maxCorners=300, qualityLevel=0.01, minDistance=10)
    if pts is None or len(pts) == 0:
        raise RuntimeError("Не удалось найти характерные точки.")

    # Берем точку ближе к центру кадра для наглядности.
    p = pts.reshape(-1, 2)
    h, w = gray.shape
    center = np.array([w / 2.0, h / 2.0], dtype=np.float32)
    idx = int(np.argmin(np.linalg.norm(p - center, axis=1)))
    return p[idx]


def draw_window(img: np.ndarray, pt: np.ndarray, window_size: int, color: tuple[int, int, int], label: str):
    x, y = int(round(pt[0])), int(round(pt[1]))
    half = window_size // 2
    x1, y1 = x - half, y - half
    x2, y2 = x + half, y + half

    cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
    cv2.circle(img, (x, y), 4, color, -1)
    cv2.putText(img, label, (x1, max(20, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2, cv2.LINE_AA)


def make_panel(base_img: np.ndarray, pt: np.ndarray, sizes: list[int], titles: list[str]):
    assert len(sizes) == len(titles)
    colors = [(50, 220, 50), (0, 220, 255), (30, 120, 255)]

    panels = []
    for sz, title, col in zip(sizes, titles, colors):
        canvas = base_img.copy()
        draw_window(canvas, pt, sz, col, f"{title}: {sz}x{sz}")
        panels.append(canvas)

    col = cv2.vconcat(panels)
    title_h = 46
    h, w = col.shape[:2]
    out = np.zeros((h + title_h, w, 3), dtype=np.uint8)
    out[title_h:, :] = col
    cv2.putText(
        out,
        "Window size effect in feature tracking (vertical layout)",
        (12, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.75,
        (230, 230, 230),
        2,
        cv2.LINE_AA,
    )
    return out


def draw_tracking_window_effect(img_path: str, out_path: str):
    img = cv2.imread(img_path)
    if img is None:
        raise FileNotFoundError(f"Не удалось открыть изображение: {img_path}")

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    pt = pick_feature(gray)

    # В вашем коде параметр wz -> реальное окно LK: (2*wz+1)x(2*wz+1)
    wz_values = [3, 5, 9]
    sizes = [2 * w + 1 for w in wz_values]  # 7x7, 11x11, 19x19
    titles = ["Small", "Medium", "Large"]

    panel = make_panel(img, pt, sizes, titles)

    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    cv2.imwrite(out_path, panel)
    print(f"Сохранено: {out_path}")
    print(f"Точка: ({pt[0]:.1f}, {pt[1]:.1f})")
    print(f"Окна (реальные размеры): {sizes}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Визуализация влияния размера окна поиска при сопровождении характерной точки."
    )
    parser.add_argument(
        "--img",
        default=r"Z:\dev\practice_2\data\Tello_dataset\line\images\rec_0177.png",
        help="Путь к изображению",
    )
    parser.add_argument(
        "--out",
        default=r"Z:\dev\practice_2\results\tracking_window_effect.png",
        help="Путь к выходному рисунку",
    )
    args = parser.parse_args()
    draw_tracking_window_effect(args.img, args.out)
