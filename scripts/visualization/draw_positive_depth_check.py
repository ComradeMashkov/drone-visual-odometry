import argparse
import os

import cv2
import numpy as np

try:
    from PIL import Image, ImageDraw, ImageFont
except Exception:
    Image = None
    ImageDraw = None
    ImageFont = None


def load_k_from_calib(calib_path: str) -> np.ndarray:
    with open(calib_path, "r", encoding="utf-8") as f:
        vals = np.fromstring(f.readline(), dtype=np.float64, sep=" ")
    if vals.size < 12:
        raise RuntimeError("Некорректный calib.txt: ожидалось минимум 12 чисел в первой строке.")
    p = vals[:12].reshape(3, 4)
    return p[:, :3]


def detect_and_match(gray1: np.ndarray, gray2: np.ndarray, max_matches: int = 1000):
    orb = cv2.ORB_create(nfeatures=3000)
    k1, d1 = orb.detectAndCompute(gray1, None)
    k2, d2 = orb.detectAndCompute(gray2, None)
    if d1 is None or d2 is None:
        raise RuntimeError("Не удалось извлечь ORB-дескрипторы.")

    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    matches = bf.match(d1, d2)
    if len(matches) < 8:
        raise RuntimeError("Недостаточно соответствий для оценки Essential Matrix.")

    matches = sorted(matches, key=lambda m: m.distance)[:max_matches]
    pts1 = np.float64([k1[m.queryIdx].pt for m in matches])
    pts2 = np.float64([k2[m.trainIdx].pt for m in matches])
    return matches, pts1, pts2


def positive_depth_count(k: np.ndarray, r: np.ndarray, t: np.ndarray, pts1: np.ndarray, pts2: np.ndarray):
    p0 = k @ np.hstack([np.eye(3), np.zeros((3, 1))])
    p1 = k @ np.hstack([r, t.reshape(3, 1)])

    q = cv2.triangulatePoints(p0, p1, pts1.T.astype(np.float64), pts2.T.astype(np.float64))
    x1 = q[:3] / (q[3] + 1e-12)
    x2 = r @ x1 + t.reshape(3, 1)

    pos1 = x1[2, :] > 0
    pos2 = x2[2, :] > 0
    both = pos1 & pos2
    return int(np.sum(both)), both, pos1, pos2


def get_font(size: int):
    if ImageFont is None:
        raise RuntimeError("Для русского текста нужен Pillow: pip install pillow")
    candidates = [
        r"C:\Windows\Fonts\arial.ttf",
        r"C:\Windows\Fonts\segoeui.ttf",
        r"C:\Windows\Fonts\tahoma.ttf",
    ]
    for p in candidates:
        if os.path.exists(p):
            return ImageFont.truetype(p, size=size)
    raise RuntimeError("Не найден системный TTF-шрифт с кириллицей.")


def put_text_ru(img_bgr: np.ndarray, text: str, xy: tuple[int, int], size: int, color_bgr: tuple[int, int, int]):
    if Image is None:
        raise RuntimeError("Для русского текста нужен Pillow: pip install pillow")
    font = get_font(size)
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    pil = Image.fromarray(img_rgb)
    draw = ImageDraw.Draw(pil)
    color_rgb = (int(color_bgr[2]), int(color_bgr[1]), int(color_bgr[0]))
    draw.text(xy, text, font=font, fill=color_rgb)
    img_out = cv2.cvtColor(np.asarray(pil), cv2.COLOR_RGB2BGR)
    img_bgr[:, :, :] = img_out


def draw_result(img1_path: str, img2_path: str, calib_path: str, out_path: str, max_matches: int = 1000):
    img1 = cv2.imread(img1_path)
    img2 = cv2.imread(img2_path)
    if img1 is None or img2 is None:
        raise FileNotFoundError("Не удалось открыть один из входных кадров.")

    k = load_k_from_calib(calib_path)
    g1 = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY)
    g2 = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY)

    matches, pts1, pts2 = detect_and_match(g1, g2, max_matches=max_matches)
    e, mask_e = cv2.findEssentialMat(pts1, pts2, k, method=cv2.RANSAC, prob=0.999, threshold=1.0)
    if e is None or mask_e is None:
        raise RuntimeError("Не удалось оценить Essential Matrix.")

    inliers = mask_e.ravel().astype(bool)
    pts1_in = pts1[inliers]
    pts2_in = pts2[inliers]
    if np.sum(inliers) < 8:
        raise RuntimeError("Слишком мало inlier-точек после RANSAC.")

    r1, r2, t = cv2.decomposeEssentialMat(e)
    t = t.reshape(3)
    candidates = [
        ("R1, +t", r1, t),
        ("R1, -t", r1, -t),
        ("R2, +t", r2, t),
        ("R2, -t", r2, -t),
    ]

    stats = []
    for name, r, tv in candidates:
        cnt, mask_both, pos1, pos2 = positive_depth_count(k, r, tv, pts1_in, pts2_in)
        stats.append((name, cnt, mask_both, pos1, pos2))

    best_idx = int(np.argmax([s[1] for s in stats]))
    best_name, best_cnt, best_mask, best_pos1, best_pos2 = stats[best_idx]
    labels = [s[0] for s in stats]
    counts = [s[1] for s in stats]

    both_pos = int(np.sum(best_pos1 & best_pos2))
    cam1_only = int(np.sum(best_pos1 & (~best_pos2)))
    cam2_only = int(np.sum((~best_pos1) & best_pos2))
    both_neg = int(np.sum((~best_pos1) & (~best_pos2)))

    info_h = 260
    img_h, img_w = img1.shape[:2]
    canvas = np.full((info_h + img_h, img_w, 3), 22, dtype=np.uint8)

    put_text_ru(canvas, f"Проверка положительной глубины | выбран: {best_name}", (12, 12), 26, (235, 235, 235))
    put_text_ru(canvas, f"Inlier-соответствий: {int(np.sum(inliers))}", (12, 48), 20, (210, 210, 210))

    max_count = max(counts) if counts else 1
    x0, y0 = 20, 92
    bar_w, gap, bar_h_max = 110, 26, 95
    for i, (name, cnt) in enumerate(zip(labels, counts)):
        h = int(round((cnt / max_count) * bar_h_max))
        x = x0 + i * (bar_w + gap)
        y_top = y0 + (bar_h_max - h)
        color = (60, 140, 230) if i != best_idx else (30, 180, 250)
        cv2.rectangle(canvas, (x, y_top), (x + bar_w, y0 + bar_h_max), color, -1)
        cv2.rectangle(canvas, (x, y0), (x + bar_w, y0 + bar_h_max), (180, 180, 180), 1)
        put_text_ru(canvas, name, (x + 6, y0 + bar_h_max + 8), 16, (220, 220, 220))
        put_text_ru(canvas, str(cnt), (x + 8, y_top - 22), 16, (230, 230, 230))
        if i == best_idx:
            put_text_ru(canvas, "выбран", (x + 8, y0 + bar_h_max + 28), 15, (80, 230, 255))

    cat_x = min(img_w - 300, 560)
    put_text_ru(canvas, "Разбиение по знаку глубины:", (cat_x, 88), 18, (220, 220, 220))
    rows = [
        ("обе +", both_pos, (50, 205, 50)),
        ("только cam1 +", cam1_only, (240, 160, 60)),
        ("только cam2 +", cam2_only, (180, 120, 250)),
        ("обе -", both_neg, (50, 70, 230)),
    ]
    for j, (name, val, col) in enumerate(rows):
        y = 116 + 28 * j
        cv2.circle(canvas, (cat_x + 7, y + 6), 6, col, -1)
        put_text_ru(canvas, f"{name}: {val}", (cat_x + 18, y - 2), 17, (220, 220, 220))

    img_vis = img1.copy()
    p = pts1_in
    for i in np.where(~best_mask)[0]:
        x, y = int(round(p[i, 0])), int(round(p[i, 1]))
        cv2.circle(img_vis, (x, y), 3, (0, 0, 255), -1)
    for i in np.where(best_mask)[0]:
        x, y = int(round(p[i, 0])), int(round(p[i, 1]))
        cv2.circle(img_vis, (x, y), 3, (0, 220, 0), -1)
    put_text_ru(img_vis, "зеленые: положит. глубина в обеих камерах | красные: невалидные", (10, 10), 20, (240, 240, 240))

    canvas[info_h:, :] = img_vis

    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    cv2.imwrite(out_path, canvas)
    print(f"Сохранено: {out_path}")
    print(f"Выбранный кандидат: {best_name}, positive-depth count = {best_cnt}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Рисунок проверки положительной глубины точек при выборе корректной позы камеры."
    )
    parser.add_argument("--img1", default=r"Z:\dev\practice_2\data\Tello_dataset\line\images\rec_0177.png", help="Первый кадр")
    parser.add_argument("--img2", default=r"Z:\dev\practice_2\data\Tello_dataset\line\images\rec_0178.png", help="Второй кадр")
    parser.add_argument("--calib", default=r"Z:\dev\practice_2\data\Tello_dataset\line\calib.txt", help="Путь к calib.txt")
    parser.add_argument("--out", default=r"Z:\dev\practice_2\results\positive_depth_check_0177_0178_analytic_cv2.png", help="Куда сохранить рисунок")
    parser.add_argument("--max-matches", type=int, default=1000)
    args = parser.parse_args()

    draw_result(
        img1_path=args.img1,
        img2_path=args.img2,
        calib_path=args.calib,
        out_path=args.out,
        max_matches=args.max_matches,
    )
