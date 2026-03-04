import argparse
import os

import cv2
import numpy as np


def _make_pyramid(gray: np.ndarray, levels: int):
    pyr = [gray]
    for _ in range(1, levels):
        pyr.append(cv2.pyrDown(pyr[-1]))
    return pyr


def _draw_level(img_gray: np.ndarray, p0: np.ndarray, p1: np.ndarray, level_idx: int):
    vis = cv2.cvtColor(img_gray, cv2.COLOR_GRAY2BGR)
    p0r = p0.reshape(-1, 2)
    p1r = p1.reshape(-1, 2)
    d = p1r - p0r
    med = float(np.median(np.linalg.norm(d, axis=1))) if len(d) else 0.0

    for a, b in zip(p0r, p1r):
        x0, y0 = int(round(a[0])), int(round(a[1]))
        x1, y1 = int(round(b[0])), int(round(b[1]))
        cv2.arrowedLine(vis, (x0, y0), (x1, y1), (0, 220, 255), 1, tipLength=0.25)
        cv2.circle(vis, (x0, y0), 2, (0, 255, 0), -1)

    h, w = vis.shape[:2]
    title = f"Level {level_idx}  median|d|={med:.2f}px"
    cv2.rectangle(vis, (0, 0), (w, 24), (20, 20, 20), -1)
    cv2.putText(vis, title, (8, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (230, 230, 230), 1, cv2.LINE_AA)
    return vis


def draw_pyramidal_tracking_levels(
    img1_path: str,
    img2_path: str,
    out_path: str,
    levels: int = 4,
    max_corners: int = 250,
):
    img1 = cv2.imread(img1_path)
    img2 = cv2.imread(img2_path)
    if img1 is None or img2 is None:
        raise FileNotFoundError("Не удалось открыть один из кадров.")

    g1 = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY)
    g2 = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY)

    p0_full = cv2.goodFeaturesToTrack(g1, maxCorners=max_corners, qualityLevel=0.01, minDistance=8)
    if p0_full is None or len(p0_full) == 0:
        raise RuntimeError("Не найдены признаки для сопровождения.")

    pyr1 = _make_pyramid(g1, levels)
    pyr2 = _make_pyramid(g2, levels)

    level_panels = []
    # Рисуем от грубого уровня (max index) к детальному (0)
    for l in range(levels - 1, -1, -1):
        scale = 2 ** l
        p0_l = p0_full / scale

        p1_l, st, _ = cv2.calcOpticalFlowPyrLK(
            pyr1[l],
            pyr2[l],
            p0_l,
            None,
            winSize=(15, 15),
            maxLevel=0,  # Поток только на текущем уровне
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01),
        )
        if p1_l is None or st is None:
            continue

        st = st.reshape(-1).astype(bool)
        p0_ok = p0_l[st]
        p1_ok = p1_l[st]
        if len(p0_ok) == 0:
            continue

        vis_l = _draw_level(pyr1[l], p0_ok, p1_ok, l)
        level_panels.append(vis_l)

    if not level_panels:
        raise RuntimeError("Не удалось построить уровни пирамидального сопровождения.")

    # Приведение к общей ширине для вертикального стека
    max_w = max(p.shape[1] for p in level_panels)
    padded = []
    for p in level_panels:
        h, w = p.shape[:2]
        if w < max_w:
            pad = np.zeros((h, max_w - w, 3), dtype=np.uint8)
            p = np.hstack([p, pad])
        padded.append(p)

    panel = np.vstack(padded)
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    cv2.imwrite(out_path, panel)
    print(f"Сохранено: {out_path}")
    print(f"Уровней визуализировано: {len(level_panels)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Многоуровневое (пирамидальное) сопровождение признаков по уровням."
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
        default=r"Z:\dev\practice_2\results\pyramidal_tracking_0177_0178.png",
        help="Путь к выходному изображению",
    )
    parser.add_argument("--levels", type=int, default=4)
    parser.add_argument("--max-corners", type=int, default=250)
    args = parser.parse_args()

    draw_pyramidal_tracking_levels(
        img1_path=args.img1,
        img2_path=args.img2,
        out_path=args.out,
        levels=args.levels,
        max_corners=args.max_corners,
    )
