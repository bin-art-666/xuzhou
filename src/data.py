"""装载研究主表，并用三个年鉴摘表复核农业数据。"""
import csv
from pathlib import Path

import numpy as np
from openpyxl import load_workbook

YEAR, YIELD, FERT, TEMP, RAIN = range(5)
YEARS = np.arange(1998, 2025)
FIELDS = ("harvest_year", "wheat_yield_kg_mu", "fertilizer_intensity_kg_mu",
          "season_temp_c", "season_precip_mm")
INDICATORS = ((YIELD, "小麦单产", "公斤/亩"), (FERT, "区域施肥强度", "折纯公斤/亩"),
              (TEMP, "生长季均温", "℃"), (RAIN, "生长季累计降水", "毫米"))


def _load_csv(path: Path, fields: tuple) -> np.ndarray:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = [[float(row[key]) for key in fields] for row in csv.DictReader(stream)]
    data = np.array(rows, dtype=float)
    if data.shape != (len(YEARS), len(fields)) or not np.isfinite(data).all():
        raise ValueError(f"{path.name} 应有27行完整数值。")
    data = data[data[:, YEAR].argsort()]
    if not np.array_equal(data[:, YEAR], YEARS):
        raise ValueError("收获年须从1998年连续至2024年，每年仅出现一次。")
    return data


def load_annual_series(path: Path) -> np.ndarray:
    return _load_csv(path, FIELDS)


def _yearbook(path, sheet):
    book = load_workbook(path, data_only=True, read_only=True)
    try:
        records = {}
        for row in book[sheet].iter_rows(min_row=2, values_only=True):
            if row[0] not in YEARS:
                continue
            if row[0] in records:
                raise ValueError(f"{path.name} 重复列出 {row[0]} 年。")
            records[row[0]] = row
        return records
    finally:
        book.close()


def audit_agriculture(data_dir):
    extra = ("fertilizer_nutrients_t", "crop_sown_area_kha", "wheat_yield_kg_ha")
    annual = _load_csv(data_dir / "processed/xuzhou_wheat_1998_2024.csv", FIELDS + extra)
    interim = data_dir / "interim"
    old = _yearbook(interim / "徐州农业逐年数据_1980-1999.xlsx", "逐年数据")
    wheat = _yearbook(interim / "徐州市小麦单产_2000-2024.xlsx", "徐州市小麦")
    fert = _yearbook(interim / "徐州全市化肥与播种面积_2000-2024.xlsx", "逐年数据")
    checks = []
    for row in annual:
        year = int(row[YEAR])
        if year < 2000:
            ref = old[year]
            area, nutrients, kg_ha, total, all_area = ref[2], ref[3], ref[4], ref[6], ref[1]
        else:
            ref = wheat[year]
            area, kg_ha, total = ref[1], ref[2], ref[4]
            nutrients, all_area = fert[year][1:3]
        if min(area, all_area, total, nutrients, kg_ha) <= 0:
            raise ValueError(f"{year}年面积、用肥量或产量非正。")
        intensity = nutrients / all_area / 15
        expected = [kg_ha / 15, intensity, nutrients, all_area, kg_ha]
        if not np.allclose(row[[YIELD, FERT, 5, 6, 7]], expected, rtol=0, atol=1e-7):
            raise ValueError(f"{year} 年农业主表与年鉴摘表或换算公式不符。")
        recovered = total / area / 15
        checks.append((year, kg_ha / 15, total, area, recovered, recovered - kg_ha / 15,
                       nutrients, all_area, intensity))
    return annual[:, :5], checks
