"""Đặc trưng một bước với thông tin tối đa đến cuối ngày quan sát."""

import holidays
import numpy as np
import pandas as pd


def build_features(y: pd.Series, lags=(1, 7), windows=(7, 30, 90)):
    if not isinstance(y.index, pd.DatetimeIndex) or not y.index.is_unique or not y.index.is_monotonic_increasing:
        raise ValueError("Cần DatetimeIndex tăng dần và không trùng")
    if not y.index.equals(pd.date_range(y.index[0], y.index[-1], freq="D")):
        raise ValueError("Cần trục ngày liên tục; giá trị thiếu phải giữ là NaN")
    if any(lag < 1 for lag in lags) or any(window < 2 for window in windows):
        raise ValueError("Lag và cửa sổ không hợp lệ")
    x = pd.DataFrame(index=y.index)
    for lag in lags:
        x[f"lag_{lag}"] = y.shift(lag - 1)
    for window in windows:
        rolling = y.rolling(window, min_periods=window)
        for name in ("mean", "std", "min", "max", "skew"):
            x[f"rolling_{name}_{window}"] = getattr(rolling, name)()
    # Đặc trưng lịch gắn với ngày dự báo t+1, là thông tin đã biết trước.
    dates = y.index + pd.Timedelta(days=1)
    for name, value, period in (("weekday", dates.day_of_week, 7), ("month", dates.month - 1, 12)):
        x[f"{name}_sin"] = np.sin(2 * np.pi * value / period)
        x[f"{name}_cos"] = np.cos(2 * np.pi * value / period)
    vietnam_holidays = holidays.country_holidays("VN", years=sorted(set(dates.year)))
    x["holiday_vn"] = [int(date.date() in vietnam_holidays) for date in dates]
    # Thành phần xu hướng và mùa vụ nhân quả: trung bình 7 ngày và trung bình
    # các phần dư cùng thứ trong 8 tuần đã quan sát, không dùng STL hai phía.
    trend = y.rolling(7, min_periods=7).mean()
    detrended = y - trend
    seasonal = sum(detrended.shift(7 * k) for k in range(1, 9)) / 8
    x["decomp_trend_7"] = trend
    x["decomp_seasonal_weekly"] = seasonal
    x["decomp_deseasonalized"] = y - seasonal
    return x, y.shift(-1).rename("target")


def chronological_split(index: pd.DatetimeIndex, validation_start, test_start, test_end):
    target_dates = index + pd.Timedelta(days=1)
    validation_start, test_start, test_end = map(pd.Timestamp, (validation_start, test_start, test_end))
    if not validation_start < test_start <= test_end:
        raise ValueError("Ranh giới split không hợp lệ")
    return tuple(pd.Series(mask, index=index) for mask in (
        target_dates < validation_start,
        (target_dates >= validation_start) & (target_dates < test_start),
        (target_dates >= test_start) & (target_dates <= test_end),
    ))
