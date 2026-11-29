"""由CMFD格点子集计算截至6月和截至5月的市域小麦季气候。"""
import calendar
from datetime import date

import numpy as np
from scipy.io import netcdf_file

from .data import YEARS


def wheat_seasons(path):
    with netcdf_file(path, "r", mmap=False) as dataset:
        v = dataset.variables
        if (v["temp"].units != b"K" or v["prec"].units != b"kg m-2 s-1"
                or v["time_bounds"].units != b"days since 1997-10-01 00:00:00"):
            raise ValueError("气象文件的物理单位或时间原点不符。")
        weight = v["weight"].data.astype(float)
        temperature = v["temp"].data.astype(float)
        precipitation = v["prec"].data.astype(float)
        bounds = v["time_bounds"].data.copy()
    if (not np.isfinite(weight).all() or (weight <= 0).any()
            or not np.isclose(weight.sum(), 1, rtol=0, atol=1e-9)):
        raise ValueError("格点的市域面积权重应为正，且和为1。")
    days, expected = [], []
    origin = date(1997, 10, 1)
    for year in YEARS:
        for month in (10, 11, 12, 1, 2, 3, 4, 5, 6):
            actual_year = int(year) - int(month >= 10)
            day_count = calendar.monthrange(actual_year, month)[1]
            start = (date(actual_year, month, 1) - origin).days
            days.append(day_count)
            expected.append((start, start + day_count))
    if not np.array_equal(bounds, expected) or temperature.shape != (len(days), len(weight)):
        raise ValueError("格点文件缺月或时间顺序与27个小麦季不一致。")
    if (precipitation.shape != temperature.shape or not np.isfinite(temperature).all()
            or not np.isfinite(precipitation).all() or (precipitation < 0).any()):
        raise ValueError("气温或降水存在无效格点。")
    days = np.array(days).reshape(-1, 9)
    temp = ((temperature - 273.15) @ weight).reshape(-1, 9)
    rain = (precipitation @ weight).reshape(-1, 9) * days * 86400

    def aggregate(month_count):
        count = days[:, :month_count]
        mean_temp = (temp[:, :month_count] * count).sum(axis=1) / count.sum(axis=1)
        return np.column_stack((mean_temp, rain[:, :month_count].sum(axis=1)))

    return aggregate(9), aggregate(8)
