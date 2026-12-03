"""Đọc dữ liệu DATATHON mà không thay đổi các giá trị quan sát."""

from pathlib import Path

import numpy as np
import pandas as pd


def load_datathon_sales(data_dir: Path) -> pd.DataFrame:
    data = pd.read_csv(Path(data_dir) / "sales.csv")
    columns = ["Date", "Revenue", "COGS"]
    missing = set(columns) - set(data.columns)
    if missing:
        raise ValueError(f"Thiếu cột: {sorted(missing)}")
    data = data[columns].copy()
    data["Date"] = pd.to_datetime(data["Date"], format="%Y-%m-%d", errors="raise")
    if data["Date"].isna().any():
        raise ValueError("Ngày không được để trống")
    if data["Date"].duplicated().any():
        raise ValueError("Ngày bị trùng")
    for column in ("Revenue", "COGS"):
        data[column] = pd.to_numeric(data[column], errors="raise")
        if np.isinf(data[column].dropna()).any():
            raise ValueError(f"{column} chứa giá trị vô hạn")
    return data.sort_values("Date").reset_index(drop=True)
