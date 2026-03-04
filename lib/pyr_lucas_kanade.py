import cv2
import numpy as np

from lib.rejection import inlier_dynamic, inlier_static


def lucas_pyramidal(img1_, img2_, number_featues, wz, level, k, inlier_threshold, static):
    img1 = cv2.cvtColor(img1_, cv2.COLOR_BGR2GRAY)
    img2 = cv2.cvtColor(img2_, cv2.COLOR_BGR2GRAY)
    shape = img1.shape

    features = cv2.goodFeaturesToTrack(
        img1,
        maxCorners=int(number_featues),
        qualityLevel=0.01,
        minDistance=10,
    )
    if features is None or len(features) == 0:
        empty = np.empty((0, 2), dtype=np.float64)
        foes = np.array([shape[1] / 2.0, shape[0] / 2.0], dtype=np.float64) if static else np.empty((0, 2))
        return empty, empty, foes

    p0 = np.asarray(features, dtype=np.float32).reshape(-1, 1, 2)
    lk_params = dict(
        winSize=(int(2 * wz + 1), int(2 * wz + 1)),
        maxLevel=max(int(level) - 1, 0),
        criteria=(
            cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT,
            max(int(k), 1),
            0.03,
        ),
    )

    p1, status, _ = cv2.calcOpticalFlowPyrLK(img1, img2, p0, None, **lk_params)
    if p1 is None or status is None:
        empty = np.empty((0, 2), dtype=np.float64)
        foes = np.array([shape[1] / 2.0, shape[0] / 2.0], dtype=np.float64) if static else np.empty((0, 2))
        return empty, empty, foes

    status = status.reshape(-1).astype(bool)
    q2 = p0.reshape(-1, 2)[status].astype(np.float64)
    q3_raw = p1.reshape(-1, 2)[status].astype(np.float64)

    finite = np.isfinite(q2).all(axis=1) & np.isfinite(q3_raw).all(axis=1)
    q2 = q2[finite]
    q3_raw = q3_raw[finite]

    if q2.shape[0] == 0:
        empty = np.empty((0, 2), dtype=np.float64)
        foes = np.array([shape[1] / 2.0, shape[0] / 2.0], dtype=np.float64) if static else np.empty((0, 2))
        return empty, empty, foes

    d = q3_raw - q2

    if static:
        q2, d, foes = inlier_static(q2, d, shape, inlier_threshold)
    else:
        q2, d, foes = inlier_dynamic(q2, d, shape, inlier_threshold)

    q3 = q2 + d
    return q2, q3, foes
