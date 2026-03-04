import argparse
import os

import cv2
import numpy as np


def draw_displacement(
    img1_path: str,
    img2_path: str,
    out_path: str,
    max_corners: int = 300,
    quality_level: float = 0.01,
    min_distance: int = 8,
    scale: float = 12.0,
    min_arrow_px: float = 6.0,
):
    img1 = cv2.imread(img1_path)
    img2 = cv2.imread(img2_path)
    if img1 is None or img2 is None:
        raise FileNotFoundError("Не удалось открыть один из входных кадров.")

    gray1 = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY)
    gray2 = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY)

    p0 = cv2.goodFeaturesToTrack(
        gray1,
        maxCorners=max_corners,
        qualityLevel=quality_level,
        minDistance=min_distance,
    )
    if p0 is None or len(p0) == 0:
        raise RuntimeError("Характерные точки не найдены.")

    p1, st, _ = cv2.calcOpticalFlowPyrLK(
        gray1,
        gray2,
        p0,
        None,
        winSize=(15, 15),
        maxLevel=3,
        criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01),
    )
    if p1 is None or st is None:
        raise RuntimeError("Не удалось вычислить оптический поток.")

    st = st.reshape(-1).astype(bool)
    p0g = p0.reshape(-1, 2)[st]
    p1g = p1.reshape(-1, 2)[st]

    vis = img1.copy()
    for a, b in zip(p0g, p1g):
        x0, y0 = int(a[0]), int(a[1])
        dx = float(b[0] - a[0])
        dy = float(b[1] - a[1])
        mag = float(np.hypot(dx, dy))

        # Усиливаем короткие векторы, чтобы смещение было видно на статичной картинке.
        if mag > 1e-6:
            draw_len = max(mag * scale, min_arrow_px)
            ux, uy = dx / mag, dy / mag
            x1 = int(round(a[0] + ux * draw_len))
            y1 = int(round(a[1] + uy * draw_len))
        else:
            x1, y1 = x0, y0

        cv2.arrowedLine(vis, (x0, y0), (x1, y1), (0, 200, 255), 2, tipLength=0.35)
        cv2.circle(vis, (x0, y0), 2, (0, 255, 0), -1)

    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    cv2.imwrite(out_path, vis)
    print(f"Сохранено: {out_path}")
    print(f"Точек исходно: {len(p0)}, успешно отслежено: {len(p0g)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Визуализация смещения характерных точек между 2 кадрами."
    )
    parser.add_argument(
        "--img1",
        default=r"Z:\dev\practice_2\data\Tello_dataset\line\images\rec_0177.png",
        help="Путь к первому кадру",
    )
    parser.add_argument(
        "--img2",
        default=r"Z:\dev\practice_2\data\Tello_dataset\line\images\rec_0178.png",
        help="Путь ко второму кадру",
    )
    parser.add_argument(
        "--out",
        default=r"Z:\dev\practice_2\results\feature_displacement_0177_0178.png",
        help="Путь сохранения изображения-результата",
    )
    parser.add_argument("--max-corners", type=int, default=300)
    parser.add_argument("--scale", type=float, default=12.0, help="Масштаб отображения векторов")
    parser.add_argument("--min-arrow-px", type=float, default=6.0, help="Минимальная длина стрелки в пикселях")
    args = parser.parse_args()

    draw_displacement(
        img1_path=args.img1,
        img2_path=args.img2,
        out_path=args.out,
        max_corners=args.max_corners,
        scale=args.scale,
        min_arrow_px=args.min_arrow_px,
    )
