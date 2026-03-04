import argparse
import os

import cv2
import numpy as np


def _detect_and_match(gray1: np.ndarray, gray2: np.ndarray, max_matches: int = 200):
    orb = cv2.ORB_create(nfeatures=2000)
    k1, d1 = orb.detectAndCompute(gray1, None)
    k2, d2 = orb.detectAndCompute(gray2, None)
    if d1 is None or d2 is None or len(k1) < 8 or len(k2) < 8:
        raise RuntimeError("Недостаточно ключевых точек для построения эпиполярной геометрии.")

    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    matches = bf.match(d1, d2)
    if len(matches) < 8:
        raise RuntimeError("Недостаточно совпадений признаков.")

    matches = sorted(matches, key=lambda m: m.distance)[:max_matches]
    pts1 = np.float32([k1[m.queryIdx].pt for m in matches])
    pts2 = np.float32([k2[m.trainIdx].pt for m in matches])
    return pts1, pts2


def _draw_lines(img: np.ndarray, lines: np.ndarray, pts: np.ndarray, seed: int = 0):
    out = img.copy()
    h, w = out.shape[:2]
    rng = np.random.default_rng(seed)
    for r, p in zip(lines, pts):
        color = tuple(int(c) for c in rng.integers(50, 255, size=3))
        a, b, c = r
        if abs(b) > 1e-6:
            x0, y0 = 0, int(round(-c / b))
            x1, y1 = w - 1, int(round(-(c + a * (w - 1)) / b))
        else:
            x = int(round(-c / a)) if abs(a) > 1e-6 else 0
            x0, y0 = x, 0
            x1, y1 = x, h - 1
        cv2.line(out, (x0, y0), (x1, y1), color, 1)
        cv2.circle(out, (int(round(p[0])), int(round(p[1]))), 4, color, -1)
    return out


def draw_epipolar_geometry(img1_path: str, img2_path: str, out_path: str):
    img1 = cv2.imread(img1_path)
    img2 = cv2.imread(img2_path)
    if img1 is None or img2 is None:
        raise FileNotFoundError("Не удалось открыть один из входных кадров.")

    gray1 = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY)
    gray2 = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY)

    pts1, pts2 = _detect_and_match(gray1, gray2, max_matches=300)

    F, mask = cv2.findFundamentalMat(pts1, pts2, cv2.FM_RANSAC, 1.0, 0.99)
    if F is None or mask is None:
        raise RuntimeError("Не удалось оценить фундаментальную матрицу.")

    inliers = mask.ravel().astype(bool)
    pts1_in = pts1[inliers]
    pts2_in = pts2[inliers]
    if len(pts1_in) < 8:
        raise RuntimeError("Слишком мало inlier-точек после RANSAC.")

    lines1 = cv2.computeCorrespondEpilines(pts2_in.reshape(-1, 1, 2), 2, F).reshape(-1, 3)
    lines2 = cv2.computeCorrespondEpilines(pts1_in.reshape(-1, 1, 2), 1, F).reshape(-1, 3)

    vis1 = _draw_lines(img1, lines1, pts1_in, seed=1)
    vis2 = _draw_lines(img2, lines2, pts2_in, seed=2)

    title_h = 34
    panel = np.ones((max(vis1.shape[0], vis2.shape[0]) + title_h, vis1.shape[1] + vis2.shape[1], 3), dtype=np.uint8) * 20
    panel[title_h : title_h + vis1.shape[0], : vis1.shape[1]] = vis1
    panel[title_h : title_h + vis2.shape[0], vis1.shape[1] : vis1.shape[1] + vis2.shape[1]] = vis2
    cv2.putText(panel, "Image 1: points + epilines from Image 2", (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (220, 220, 220), 1, cv2.LINE_AA)
    cv2.putText(panel, "Image 2: points + epilines from Image 1", (vis1.shape[1] + 10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (220, 220, 220), 1, cv2.LINE_AA)

    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    cv2.imwrite(out_path, panel)
    print(f"Сохранено: {out_path}")
    print(f"Всего совпадений: {len(pts1)}, inliers (RANSAC): {len(pts1_in)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Рисование эпиполярной геометрии для пары кадров.")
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
        default=r"Z:\dev\practice_2\results\epipolar_geometry_0177_0178.png",
        help="Путь к выходному изображению",
    )
    args = parser.parse_args()
    draw_epipolar_geometry(args.img1, args.img2, args.out)
