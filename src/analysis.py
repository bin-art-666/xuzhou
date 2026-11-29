"""计算单产与施肥、气候的原始相关和偏相关，并按峰值年分段。"""
import numpy as np

from .data import FERT, INDICATORS, RAIN, TEMP, YEAR, YIELD, load_annual_series

PERIODS = ((1998, 2024), (1998, 2008), (2009, 2024))


def residuals(pair, controls):
    design = np.column_stack((np.ones(len(pair)), controls))
    coefficients, _, rank, _ = np.linalg.lstsq(design, pair, rcond=None)
    if rank < design.shape[1]:
        raise ValueError("控制变量线性相关，无法分别估计。")
    return pair - design @ coefficients


def residual_correlation(pair, controls):
    return float(np.corrcoef(residuals(pair, controls).T)[0, 1])


def fert_controls(data, *, with_year=True, quadratic=False):
    controls = data[:, [TEMP, RAIN]]
    if with_year:
        trend = data[:, YEAR] - np.mean(data[:, YEAR])
        controls = np.column_stack((controls, trend))
        if quadratic:
            controls = np.column_stack((controls, trend**2))
    return controls


def fertilizer_correlations(data):
    rows = []
    for start, end in PERIODS:
        sub = data[(data[:, YEAR] >= start) & (data[:, YEAR] <= end)]
        pair = sub[:, [YIELD, FERT]]
        raw = float(np.corrcoef(pair.T)[0, 1])
        climate = residual_correlation(pair, fert_controls(sub, with_year=False))
        adjusted = residual_correlation(pair, fert_controls(sub))
        rows.append((start, end, len(sub), raw, climate, adjusted))
    return rows


def predictor_correlations(data):
    rows = []
    for col, name, _ in INDICATORS[1:]:
        pair = data[:, [YIELD, col]]
        others = [x for x in (FERT, TEMP, RAIN) if x != col]
        controls = data[:, others]
        trend = data[:, YEAR] - data[:, YEAR].mean()
        rows.append((name, len(data), float(np.corrcoef(pair.T)[0, 1]),
                     residual_correlation(pair, controls),
                     residual_correlation(pair, np.column_stack((controls, trend)))))
    return rows
