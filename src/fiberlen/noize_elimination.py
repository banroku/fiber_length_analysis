from __future__ import annotations

import numpy as np
import cv2


def noize_elimination(img_binarized: np.ndarray, eliminate_length: int) -> np.ndarray:
    """
    ノイズ除去（OpenCV, 外接矩形の w/h ベース）

    方針：
      連結成分ごとに外接矩形 (x, y, w, h) を求め、
      w と h の両方が eliminate_length 未満の成分を除去する。

    判定条件：
      keep if (w >= eliminate_length) or (h >= eliminate_length)
      remove if (w < eliminate_length) and (h < eliminate_length)

    連結性：
      8連結

    Parameters
    ----------
    img_binarized : bool or {0,1} ndarray
        True/1 が前景（繊維）
    eliminate_length : int
        除去しきい値 [px]

    Returns
    -------
    img_for_skeletonized : bool ndarray
    """
    foreground = np.asarray(img_binarized) != 0
    elim = int(eliminate_length)
    if elim <= 1:
        # すべての前景成分は幅・高さともに1px以上。
        return foreground

    _, labels, stats, _ = cv2.connectedComponentsWithStats(
        foreground.astype(np.uint8), connectivity=8
    )

    # ラベルごとの判定をまとめて行い、画像全体の反復走査を避ける。
    keep = (stats[:, cv2.CC_STAT_WIDTH] >= elim) | (stats[:, cv2.CC_STAT_HEIGHT] >= elim)
    keep[0] = False  # 背景
    if keep[1:].all():
        return foreground
    count = np.count_nonzero(keep)
    if count == 1:
        return (labels == int(keep.argmax())).reshape(foreground.shape)
    if count == 0:
        return np.zeros_like(foreground)
    return keep[labels].reshape(foreground.shape)
