"""Đánh giá điền khuyết hồi cứu theo các vị trí quan sát được."""

import numpy as np
import pandas as pd


def _local_polynomial(values: pd.Series, degree: int) -> pd.Series:
    """Evaluate a polynomial fitted to nearby observations on both sides."""
    data = values.to_numpy(copy=True)
    observed = np.flatnonzero(np.isfinite(data))
    if len(observed) < degree + 1:
        return values.copy()
    for position in np.flatnonzero(np.isnan(data)):
        split = np.searchsorted(observed, position)
        if split == 0 or split == len(observed):
            continue
        # Start with the closest point on each side. Extend to the nearest
        # remaining points, preferring the earlier observation on a tie.
        left, right = split - 1, split + 1
        while right - left < degree + 1:
            if right == len(observed) or (
                left > 0 and position - observed[left - 1] <= observed[right] - position
            ):
                left -= 1
            else:
                right += 1
        neighbors = observed[left:right]
        coefficients = np.polynomial.polynomial.polyfit(
            neighbors - position, data[neighbors], degree
        )
        data[position] = coefficients[0]
    return pd.Series(data, index=values.index, name=values.name)


def create_mask(values: pd.Series, fraction: float = 0.05, seed: int = 42) -> pd.Series:
    if not 0 < fraction < 1:
        raise ValueError("fraction phải nằm giữa 0 và 1")
    available = np.flatnonzero(values.notna().to_numpy())
    count = int(round(len(available) * fraction))
    if count == 0:
        raise ValueError("Không đủ giá trị quan sát để tạo mask")
    positions = np.random.default_rng(seed).choice(available, size=count, replace=False)
    mask = pd.Series(False, index=values.index)
    mask.iloc[positions] = True
    return mask


def impute_methods(values: pd.Series, mask: pd.Series) -> dict[str, pd.Series]:
    if not values.index.equals(mask.index) or mask.isna().any() or (mask & values.isna()).any():
        raise ValueError("Mask không hợp lệ")
    masked = values.astype(float).mask(mask)
    return {
        "ffill": masked.ffill(),
        "linear": masked.interpolate(method="linear", limit_area="inside"),
        "polynomial_2": _local_polynomial(masked, degree=2),
        "polynomial_3": _local_polynomial(masked, degree=3),
        "spline_3": masked.interpolate(method="cubicspline", limit_area="inside"),
    }


def evaluate_imputations(actual: pd.Series, mask: pd.Series,
                         predictions: dict[str, pd.Series]) -> pd.DataFrame:
    if (not predictions or not actual.index.equals(mask.index) or mask.isna().any()
            or not mask.any() or (mask & actual.isna()).any()):
        raise ValueError("Mask hoặc dự đoán không hợp lệ")
    common = mask.copy()
    for prediction in predictions.values():
        if not actual.index.equals(prediction.index):
            raise ValueError("Index dự đoán không khớp")
        common &= np.isfinite(prediction)
    if not common.any():
        raise ValueError("Không có vị trí chấm chung giữa các phương pháp")
    rows = []
    for name, prediction in predictions.items():
        valid = mask & np.isfinite(prediction)
        residual = prediction[common] - actual[common]
        rows.append({"method": name, "coverage": valid.sum() / mask.sum(),
                     "n_failed": int(mask.sum() - valid.sum()), "n_common": int(common.sum()),
                     "mae": residual.abs().mean(), "rmse": np.sqrt((residual ** 2).mean())})
    return pd.DataFrame(rows).set_index("method")
