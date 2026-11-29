"""对四项指标汇总各年的水平和波动。"""
import numpy as np

from .data import INDICATORS, YEAR


def describe(data):
    rows = []
    for col, name, unit in INDICATORS:
        values = data[:, col]
        low, high = np.argmin(values), np.argmax(values)
        rows.append((name, unit, len(values), np.mean(values), np.median(values),
                     np.std(values, ddof=1), int(data[low, YEAR]), values[low],
                     int(data[high, YEAR]), values[high]))
    return rows
