"""大津法で基準値を求め、全画面のつながり方から二値化の初期値を選ぶ（V4.6）。"""

from __future__ import annotations
import cv2
import numpy as np


def calc_otsu_threshold(img_preprocessed: np.ndarray) -> float:
    """
    比較の基準となる大津の閾値を返す。アプリの初期値は recommend_threshold で決める。

    前提
    ----
    img_preprocessed は float 0-1 を想定（subtract_backgroundの出力）

    注意
    ----
    ここでは二値化を実行しない。

    Returns
    -------
    threshold_Otsu : float
        0.0-1.0 の閾値
    """
    x = np.asarray(img_preprocessed, dtype=np.float32)

    # NaN/inf除外
    x = x[np.isfinite(x)]
    if x.size == 0:
        return 0.5

    # 0-1 を仮定（念のためクリップ）
    x = np.clip(x, 0.0, 1.0)

    # ヒストグラム（0..255）
    nbins = 256
    hist = np.bincount((x * (nbins - 1)).astype(np.int32), minlength=nbins).astype(np.float64)
    total = hist.sum()
    if total <= 0:
        return 0.5

    # 確率
    p = hist / total
    omega = np.cumsum(p)                          # class0の累積確率
    mu = np.cumsum(p * np.arange(nbins))          # class0の累積平均（濃度）
    mu_t = mu[-1]                                 # 全体平均

    # クラス間分散 sigma_b^2
    # 分母0回避のため安全に
    denom = omega * (1.0 - omega)
    sigma_b2 = np.zeros_like(denom)
    valid = denom > 1e-12
    sigma_b2[valid] = ((mu_t * omega[valid] - mu[valid]) ** 2) / denom[valid]

    k = int(np.argmax(sigma_b2))                  # 最良bin
    thr = k / float(nbins - 1)                    # 0..1へ戻す

    return float(thr)


# ノイズ除去の標準設定と同じ長辺5pxを使う。測長後の下限（µm）とは独立。
CUTOFF_PX = 5
SEARCH_STEPS = 10  # 大津の上下に10階調ずつ


def _label_components(image, threshold):
    """斜めも含めてつながった塊に番号を付け、番号ごとに外接矩形の長辺を返す。"""
    mask = (image > threshold).astype(np.uint8)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    widths = stats[:, cv2.CC_STAT_WIDTH]
    heights = stats[:, cv2.CC_STAT_HEIGHT]
    spans = np.maximum(widths, heights)
    spans[0] = 0  # 番号0は背景。塊として数えない。
    return labels, spans


def _count_small(spans):
    # 5pxちょうどは除去後にも残るが、小さな塊の増減を調べるときにも数える。
    return np.count_nonzero((spans > 0) & (spans <= CUTOFF_PX))


def _lower_threshold_changes(base_ids, base_spans, candidate_ids, candidate_spans):
    """閾値を下げたとき、元の塊がつながったか、新しい塊が増えたかを調べる。"""
    # 閾値を下げると前景は広がる。元の1つの塊は必ず候補の1つの塊に収まる。
    # 例：元の塊1と2が候補の塊7にまとまると、対応表の1番と2番が両方7になる。
    destination = np.zeros(len(base_spans), dtype=int)
    destination[base_ids] = candidate_ids

    # 候補の塊ごとに、元の5px以上の塊を何個含んでいるか数える。
    kept_before = base_spans >= CUTOFF_PX
    sources = np.bincount(destination[kept_before], minlength=len(candidate_spans))
    joins = np.count_nonzero(sources >= 2)

    # 元は小さな点だったものが成長し、5px以上になった場合も含める。
    kept_now = candidate_spans >= CUTOFF_PX
    new_kept = np.count_nonzero(kept_now & (sources == 0))

    # 大津の前景と1画素も重ならないものは完全な新出。V4.6では両方で減点する。
    overlap_pixels = np.bincount(candidate_ids, minlength=len(candidate_spans))
    new_isolated = np.count_nonzero(kept_now & (overlap_pixels == 0))
    return joins, new_isolated, new_kept


def _higher_threshold_score(base_ids, base_spans, candidate_ids, candidate_spans):
    """閾値を上げたとき、小さな塊の減少を加点し、分離と消失を減点する。"""
    # 今度は前景が縮む。候補の各塊が元のどの塊から生じたかを逆向きに調べる。
    origin = np.zeros(len(candidate_spans), dtype=int)
    origin[candidate_ids] = base_ids
    kept_now = candidate_spans >= CUTOFF_PX
    remaining = np.bincount(origin[kept_now], minlength=len(base_spans))

    # 1個のまま残れば維持、0個なら消失、2個以上なら分離。
    kept_before = base_spans >= CUTOFF_PX
    damaged = np.count_nonzero(kept_before & (remaining != 1))
    damage_rate = damaged / max(1, np.count_nonzero(kept_before))

    small_before = max(1, _count_small(base_spans))
    small_now = _count_small(candidate_spans)
    reduction_rate = (small_before - small_now) / small_before
    return reduction_rate - damage_rate


def recommend_threshold(img_preprocessed: np.ndarray) -> float:
    """背景補正済みの2次元画像（0〜1）から、手動調整前の推奨閾値を返す。

    大津を0点とし、閾値を下げた場合と上げた場合を比較する。
    結合は断裂が直った可能性を示す。別の繊維の誤結合とは区別できない。
    """
    image = np.asarray(img_preprocessed, dtype=np.float32)
    otsu = calc_otsu_threshold(image)
    if image.size == 0 or not np.isfinite(image).any():
        return otsu

    base_labels, base_spans = _label_components(image, otsu)
    foreground = base_labels > 0
    base_ids = base_labels[foreground]
    del base_labels  # 全画面のラベル画像は大きいので、必要な番号だけ残す。

    scores = {0: 0.0}
    lower_changes = {}
    for step in range(-SEARCH_STEPS, SEARCH_STEPS + 1):
        threshold = otsu + step / 255
        if step == 0 or not 0 <= threshold <= 1:
            continue

        labels, spans = _label_components(image, threshold)
        # 大津の前景と同じ座標から番号を取り出すので、画素ごとに対応が分かる。
        candidate_ids = labels[foreground]
        del labels
        if step < 0:
            lower_changes[step] = _lower_threshold_changes(
                base_ids, base_spans, candidate_ids, spans
            )
        else:
            scores[step] = _higher_threshold_score(
                base_ids, base_spans, candidate_ids, spans
            )

    # 下側の得点は、全候補の結合数が分かってから計算する。分母の0は1扱い。
    max_joins = max((counts[0] for counts in lower_changes.values()), default=0)
    kept_before = np.count_nonzero(base_spans >= CUTOFF_PX)
    for step, (joins, new_isolated, new_kept) in lower_changes.items():
        recovery = (joins - new_isolated) / max(1, max_joins)
        noise_increase = new_kept / max(1, kept_before)
        scores[step] = recovery - noise_increase

    # 同点なら大津に近い方。距離も同じなら低い方を優先する。
    best_step = 0
    for step in sorted(scores):
        if scores[step] > scores[best_step]:
            best_step = step
        elif scores[step] == scores[best_step] and abs(step) < abs(best_step):
            best_step = step
    return otsu + best_step / 255
