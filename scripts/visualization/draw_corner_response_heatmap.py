import argparse
import os

import cv2
import numpy as np


def draw_corner_response_heatmap(
    image_path: str,
    out_path: str,
    block_size: int = 3,
    ksize: int = 3,
    k: float = 0.04,
    blur_kernel: int = 5,
):
    img = cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError(f"Не удалось открыть изображение: {image_path}")

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray_f = np.float32(gray)

    # Отклик детектора Харриса
    response = cv2.cornerHarris(gray_f, block_size, ksize, k)
    response = cv2.normalize(response, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

    if blur_kernel > 1:
        if blur_kernel % 2 == 0:
            blur_kernel += 1
        response = cv2.GaussianBlur(response, (blur_kernel, blur_kernel), 0)

    heat = cv2.applyColorMap(response, cv2.COLORMAP_JET)
    overlay = cv2.addWeighted(img, 0.55, heat, 0.45, 0)

    # Выделим сильные области отклика
    thr = np.percentile(response, 95)
    mask = response >= thr
    marked = overlay.copy()
    marked[mask] = (0, 255, 255)

    title_h = 36
    h, w = img.shape[:2]
    panel = np.zeros((h + title_h, w * 3, 3), dtype=np.uint8)
    panel[title_h:, 0:w] = img
    panel[title_h:, w : 2 * w] = heat
    panel[title_h:, 2 * w : 3 * w] = marked

    cv2.putText(panel, "Original", (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (220, 220, 220), 1, cv2.LINE_AA)
    cv2.putText(panel, "Corner Response Heatmap", (w + 10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (220, 220, 220), 1, cv2.LINE_AA)
    cv2.putText(panel, "Informative Regions", (2 * w + 10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (220, 220, 220), 1, cv2.LINE_AA)

    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    cv2.imwrite(out_path, panel)
    print(f"Сохранено: {out_path}")
    print(f"Порог сильного отклика (95-й перцентиль): {thr:.2f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Тепловая карта отклика детектора угловых признаков (Harris)."
    )
    parser.add_argument(
        "--img",
        default=r"Z:\dev\practice_2\data\Tello_dataset\line\images\rec_0177.png",
        help="Путь к изображению",
    )
    parser.add_argument(
        "--out",
        default=r"Z:\dev\practice_2\results\corner_response_heatmap_0177.png",
        help="Путь к выходному изображению",
    )
    parser.add_argument("--block-size", type=int, default=3)
    parser.add_argument("--ksize", type=int, default=3)
    parser.add_argument("--k", type=float, default=0.04)
    parser.add_argument("--blur-kernel", type=int, default=5)
    args = parser.parse_args()

    draw_corner_response_heatmap(
        image_path=args.img,
        out_path=args.out,
        block_size=args.block_size,
        ksize=args.ksize,
        k=args.k,
        blur_kernel=args.blur_kernel,
    )
