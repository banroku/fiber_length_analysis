"""Local repairs for isolated straight X crossings. Coordinates are row, column."""

import numpy as np
from scipy import ndimage as nd
from skimage.draw import line
from scipy.spatial import cKDTree

K = np.ones((3, 3), np.uint8)


def _branches(sk):
    count = nd.convolve(sk.astype(np.uint8), K, mode="constant")
    return (sk & (count == 2)), nd.label(sk & (count >= 4), K)


def restore_junction(mask: np.ndarray, sk: np.ndarray) -> np.ndarray:
    """Repair nearby branches using four opposing arms inside the input mask.

    Both arrays are 2-D boolean masks. The input skeleton is never modified.
    The search distances are in pixels, tuned for fibers 2–4 pixels wide.
    """
    ends, (labels, n) = _branches(sk)
    if n < 2:
        return sk
    centers = np.array(nd.center_of_mass(labels > 0, labels, range(1, n + 1)))
    out = sk.copy()
    # Use a deterministic order and skip windows changed by earlier repairs.
    for i, j in sorted(cKDTree(centers).query_pairs(28)):
        pair = centers[[i, j]]
        c = np.rint(pair.mean(axis=0)).astype(int)
        extent = int(np.ceil(abs(pair - c).max()))
        for margin in (6, 4, 8, 3, 10, 13, 16):
            radius = extent + margin
            if np.any(c <= radius) or np.any(c + radius >= sk.shape):
                continue
            roi = tuple(slice(x - radius, x + radius + 1) for x in c)
            patch = out[roi]
            if ends[roi].any() or not np.array_equal(patch, sk[roi]):
                break
            if np.unique(labels[roi]).size > 7:
                continue
            if _repair(patch, mask[roi], radius):
                break
    return out


def _repair(patch, mask, radius):
    edge = patch.copy()
    edge[1:-1, 1:-1] = False
    anchors = np.argwhere(edge)
    if len(anchors) != 4 or nd.label(edge, K)[1] != 4:
        return False
    # Require opposing arms and a connected input patch.
    vectors = anchors - radius
    order = np.argsort(np.arctan2(*vectors.T))
    anchors = anchors[order]
    vec = vectors[order] / np.linalg.norm(vectors[order], axis=1)[:, None]
    if np.any((vec[:2] * vec[2:]).sum(axis=1) > -0.94) or nd.label(patch, K)[1] != 1:
        return False
    # First connect opposite arms directly, then try nearby common centers.
    for offset in [None, (0, 0), (-1, 0), (1, 0), (0, 1), (0, -1)]:
        candidate = edge.copy()
        if offset is None:
            for p, q in zip(anchors[:2], anchors[2:]):
                candidate[line(*p, *q)] = True
        else:
            target = radius + np.array(offset)
            for p in anchors:
                candidate[line(*p, *target)] = True
        if (candidate & ~mask).any():
            continue
        tips, (_, num) = _branches(candidate)
        if (
            num == 1
            and tips.sum() == 4
            and np.all(tips[edge])
            and nd.label(candidate, K)[1] == 1
        ):
            patch[:] = candidate
            return True
    return False
