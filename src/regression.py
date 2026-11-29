"""全期线性回归，按相邻年份相关修正系数区间，并计算诊断量。"""
import numpy as np
from scipy.stats import t

from .data import FERT, RAIN, TEMP, YEAR, YIELD


def fit_model(data):
    n = len(data)
    x = np.column_stack((np.ones(n), data[:, FERT], data[:, TEMP],
                         data[:, RAIN] / 100, data[:, YEAR] - 2011))
    y = data[:, YIELD]
    beta, _, rank, _ = np.linalg.lstsq(x, y, rcond=None)
    k = x.shape[1]
    if rank < k or n <= k:
        raise ValueError("年度回归的样本或独立解释变量不足。")
    fitted = x @ beta
    error = y - fitted
    # Newey–West协方差：滞后1年，Bartlett权重为1/2。
    scores = x * error[:, None]
    cross = scores[1:].T @ scores[:-1]
    middle = scores.T @ scores + 0.5 * (cross + cross.T)
    bread = np.linalg.inv(x.T @ x)
    covariance = (n / (n - k)) * bread @ middle @ bread
    se = np.sqrt(np.diag(covariance))
    margin = se * t.ppf(0.975, n - k)
    names = ("截距", "区域施肥强度（折纯公斤/亩）", "均温（℃）",
             "降水（100毫米）", "收获年减2011（年）")
    rows = []
    for i, name in enumerate(names):
        vif = None
        if i:
            others = np.delete(x, i, axis=1)
            residual = x[:, i] - others @ np.linalg.lstsq(others, x[:, i], rcond=None)[0]
            vif = np.sum((x[:, i] - x[:, i].mean())**2) / np.sum(residual**2)
        rows.append((name, n, n - k, beta[i], se[i], beta[i] - margin[i], beta[i] + margin[i], vif))
    return rows, fitted, error
