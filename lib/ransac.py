from __future__ import annotations

import numpy as np

try:
    from vo_core_cpp import estimate_foe as _estimate_foe_cpp  # type: ignore
except Exception:
    _estimate_foe_cpp = None


# Apply RANSAC to estimate the FOE
# flow_vectors should be an array/list of (x, y) optical-flow vectors.
def _estimate_foe_py(flow_vectors, inlier_threshold=3, num_iterations=100):
    best_foe = (0.0, 0.0)
    best_inliers = 0
    best_k = [0, 0]

    flow_vectors = np.asarray(flow_vectors, dtype=np.float64)
    for _ in range(num_iterations):
        if flow_vectors.shape[0] < 2:
            continue

        indices = np.random.choice(len(flow_vectors), 2, replace=False)
        vector1, vector2 = flow_vectors[indices[0]], flow_vectors[indices[1]]

        x1, y1 = vector1
        x2, y2 = vector2
        a = y1 - y2
        b = x2 - x1
        c = x1 * y2 - x2 * y1

        inliers = 0
        k = []
        for i, (x, y) in enumerate(flow_vectors):
            if abs(a * x + b * y + c) < inlier_threshold:
                inliers += 1
                k.append(i)

        if inliers > best_inliers:
            best_foe = (-c / (1e-10 + a), -c / (1e-10 + b))
            best_inliers = inliers
            best_k = k

        if best_inliers > 0.9 * len(flow_vectors):
            break

    return best_foe, best_k


def estimate_foe(flow_vectors, inlier_threshold=3, num_iterations=100):
    if _estimate_foe_cpp is not None:
        foe, inliers = _estimate_foe_cpp(
            np.asarray(flow_vectors, dtype=np.float64),
            float(inlier_threshold),
            int(num_iterations),
        )
        return np.asarray(foe, dtype=np.float64), list(inliers)

    return _estimate_foe_py(flow_vectors, inlier_threshold, num_iterations)
