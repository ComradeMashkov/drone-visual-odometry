import argparse
import os

import cv2
import numpy as np


def detect_and_match(gray1: np.ndarray, gray2: np.ndarray, max_matches: int = 800):
    orb = cv2.ORB_create(nfeatures=2500)
    k1, d1 = orb.detectAndCompute(gray1, None)
    k2, d2 = orb.detectAndCompute(gray2, None)
    if d1 is None or d2 is None:
        raise RuntimeError("Не удалось извлечь ORB-дескрипторы.")

    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    matches = bf.match(d1, d2)
    if len(matches) < 8:
        raise RuntimeError("Недостаточно соответствий для RANSAC.")

    matches = sorted(matches, key=lambda m: m.distance)[:max_matches]
    pts1 = np.float32([k1[m.queryIdx].pt for m in matches])
    pts2 = np.float32([k2[m.trainIdx].pt for m in matches])
    return k1, k2, matches, pts1, pts2


def draw_split_matches(
    img1_path: str,
    img2_path: str,
    out_path: str,
    max_matches: int = 800,
    ransac_thresh: float = 0.5,
):
    img1 = cv2.imread(img1_path)
    img2 = cv2.imread(img2_path)
    if img1 is None or img2 is None:
        raise FileNotFoundError("Не удалось открыть один из кадров.")

    gray1 = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY)
    gray2 = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY)

    k1, k2, matches, pts1, pts2 = detect_and_match(gray1, gray2, max_matches=max_matches)

    F, mask = cv2.findFundamentalMat(pts1, pts2, cv2.FM_RANSAC, ransac_thresh, 0.99)
    if F is None or mask is None:
        raise RuntimeError("RANSAC не смог оценить фундаментальную матрицу.")

    mask = mask.ravel().astype(bool)
    inlier_matches = [m for m, ok in zip(matches, mask) if ok]
    outlier_matches = [m for m, ok in zip(matches, mask) if not ok]

    # Один рисунок: inliers зелеными линиями, outliers красными X-маркерами.
    vis = cv2.drawMatches(
        img1,
        k1,
        img2,
        k2,
        inlier_matches,
        None,
        matchColor=(0, 180, 0),
        singlePointColor=(0, 180, 0),
        flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS,
    )

    x_shift = img1.shape[1]
    for m in outlier_matches:
        p1 = k1[m.queryIdx].pt
        p2 = k2[m.trainIdx].pt
        x1, y1 = int(round(p1[0])), int(round(p1[1]))
        x2, y2 = int(round(p2[0] + x_shift)), int(round(p2[1]))
        cv2.drawMarker(vis, (x1, y1), (0, 0, 255), markerType=cv2.MARKER_TILTED_CROSS, markerSize=10, thickness=2)
        cv2.drawMarker(vis, (x2, y2), (0, 0, 255), markerType=cv2.MARKER_TILTED_CROSS, markerSize=10, thickness=2)

    title_h = 42
    h, w = vis.shape[:2]
    panel = np.zeros((h + title_h, w, 3), dtype=np.uint8)
    panel[title_h:, :] = vis
    cv2.putText(
        panel,
        "Inliers: green lines | Outliers: red X markers (RANSAC by F)",
        (10, 20),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (230, 230, 230),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        panel,
        f"Total: {len(matches)}  Inliers: {len(inlier_matches)}  Outliers: {len(outlier_matches)}",
        (10, 36),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (230, 230, 230),
        1,
        cv2.LINE_AA,
    )

    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    cv2.imwrite(out_path, panel)
    print(f"Сохранено: {out_path}")
    print(f"Всего: {len(matches)} | Inliers: {len(inlier_matches)} | Outliers: {len(outlier_matches)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Визуализация разделения соответствий на inliers и outliers."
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
        default=r"Z:\dev\practice_2\results\inliers_outliers_0177_0178.png",
        help="Путь к выходному изображению",
    )
    parser.add_argument("--max-matches", type=int, default=800)
    parser.add_argument("--ransac-thresh", type=float, default=0.5)
    args = parser.parse_args()

    draw_split_matches(
        img1_path=args.img1,
        img2_path=args.img2,
        out_path=args.out,
        max_matches=args.max_matches,
        ransac_thresh=args.ransac_thresh,
    )
