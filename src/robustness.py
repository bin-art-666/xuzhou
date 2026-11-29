"""逐项替换年份趋势、气候窗口、化肥统计年以及有疑问的记录。"""
import numpy as np

from .analysis import fert_controls, residual_correlation
from .data import FERT, RAIN, TEMP, YEAR, YIELD


def run_checks(data, short_seasons, recovered_2003):
    def compute(sample, **options):
        return residual_correlation(sample[:, [YIELD, FERT]], fert_controls(sample, **options))

    rows = []
    def compare(title, scope, baseline, alternative, before, after):
        rows.append((title, scope, before, after, baseline, alternative, alternative - baseline))

    base = compute(data)
    compare("年份趋势", "1998—2024", base, compute(data, quadratic=True), "线性", "线性及平方项")
    short = data.copy()
    short[:, [TEMP, RAIN]] = short_seasons
    compare("生长季窗口", "1998—2024", base, compute(short), "上年10月至6月", "上年10月至5月")
    lagged = data[1:].copy()
    lagged[:, FERT] = data[:-1, FERT]
    compare("投入年份", "1999—2024（同一组26年）", compute(data[1:]), compute(lagged),
            "收获年化肥", "上一自然年化肥")
    early = data[data[:, YEAR] <= 2008]
    compare("1999年高点（仅控气候）", "1998—2008", compute(early, with_year=False),
            compute(early[early[:, YEAR] != 1999], with_year=False), "保留1999年", "暂时剔除1999年")
    corrected = data.copy()
    corrected[corrected[:, YEAR] == 2003, YIELD] = recovered_2003
    compare("2003年单产口径", "1998—2024", base, compute(corrected), "年鉴单产栏", "按年鉴总产及面积反算")
    omitted = [(int(row[YEAR]), base, compute(np.delete(data, i, axis=0))) for i, row in enumerate(data)]
    return rows, omitted
