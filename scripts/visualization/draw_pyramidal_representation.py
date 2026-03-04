import argparse
import os

import cv2
import numpy as np


def pick_feature(gray: np.ndarray) -> np.ndarray:
    pts = cv2.goodFeaturesToTrack(gray, maxCorners=400, qualityLevel=0.01, minDistance=10)
    if pts is None or len(pts) == 0:
        raise RuntimeError("Не удалось найти характерные точки.")
    p = pts.reshape(-1, 2)
    h, w = gray.shape
    center = np.array([w / 2.0, h / 2.0], dtype=np.float32)
    idx = int(np.argmin(np.linalg.norm(p - center, axis=1)))
    return p[idx]


def build_pyramid(gray: np.ndarray, levels: int):
    pyr = [gray]
    for _ in range(1, levels):
        pyr.append(cv2.pyrDown(pyr[-1]))
    return pyr


def draw_pyramid_representation(
    image_path: str,
    out_path: str,
    levels: int = 4,
    tile_h: int = 220,
):
    img = cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError(f"Не удалось открыть изображение: {image_path}")
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    pt0 = pick_feature(gray)  # в координатах уровня 0
    pyr = build_pyramid(gray, levels)

    # Раскладка: от грубого (слева) к детальному (справа)
    order = list(range(levels - 1, -1, -1))
    gap = 24
    title_h = 56
    caption_h = 54

    tiles = []
    point_draw_info = []  # (cx, cy) в координатах итогового canvas
    total_w = 0

    for lvl in order:
        g = pyr[lvl]
        h, w = g.shape
        scale = tile_h / float(h)
        tw = int(round(w * scale))
        tile = cv2.resize(g, (tw, tile_h), interpolation=cv2.INTER_LINEAR)
        tile = cv2.cvtColor(tile, cv2.COLOR_GRAY2BGR)

        # Координата той же точки на данном уровне
        p_lvl = pt0 / (2 ** lvl)
        x = int(round(p_lvl[0] * scale))
        y = int(round(p_lvl[1] * scale))
        x = max(0, min(tw - 1, x))
        y = max(0, min(tile_h - 1, y))

        cv2.circle(tile, (x, y), 5, (0, 255, 255), -1)
        cv2.circle(tile, (x, y), 10, (0, 180, 255), 1)

        cv2.rectangle(tile, (0, 0), (tw - 1, tile_h - 1), (180, 180, 180), 1)
        label = f"Level {lvl}  ({w}x{h})"
        cv2.putText(tile, label, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (235, 235, 235), 1, cv2.LINE_AA)

        tiles.append((tile, x, y))
        total_w += tw

    total_w += gap * (len(tiles) - 1)
    canvas_h = title_h + tile_h + caption_h
    canvas = np.zeros((canvas_h, total_w, 3), dtype=np.uint8)
    canvas[:] = (24, 24, 24)

    x_off = 0
    for i, (tile, px, py) in enumerate(tiles):
        th, tw = tile.shape[:2]
        y_off = title_h
        canvas[y_off : y_off + th, x_off : x_off + tw] = tile
        point_draw_info.append((x_off + px, y_off + py))
        x_off += tw + (gap if i < len(tiles) - 1 else 0)

    # Стрелки от грубого к детальному уровню
    for i in range(len(point_draw_info) - 1):
        p1 = point_draw_info[i]
        p2 = point_draw_info[i + 1]
        cv2.arrowedLine(canvas, p1, p2, (80, 220, 80), 2, tipLength=0.03)

    cv2.putText(
        canvas,
        "Pyramidal image representation for feature tracking",
        (14, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9,
        (240, 240, 240),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        "Coarse-to-fine refinement: displacement is estimated on coarse levels and refined on detailed levels",
        (14, title_h + tile_h + 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.56,
        (210, 210, 210),
        1,
        cv2.LINE_AA,
    )

    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    cv2.imwrite(out_path, canvas)
    print(f"Сохранено: {out_path}")
    print(f"Уровней пирамиды: {levels} | Точка уровня 0: ({pt0[0]:.1f}, {pt0[1]:.1f})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Рисунок: многоуровневое представление изображения при сопровождении признаков."
    )
    parser.add_argument(
        "--img",
        default=r"Z:\dev\practice_2\data\Tello_dataset\line\images\rec_0177.png",
        help="Путь к исходному изображению",
    )
    parser.add_argument(
        "--out",
        default=r"Z:\dev\practice_2\results\pyramidal_representation.png",
        help="Путь к выходному рисунку",
    )
    parser.add_argument("--levels", type=int, default=4, help="Количество уровней пирамиды")
    args = parser.parse_args()

    draw_pyramid_representation(args.img, args.out, levels=args.levels)
