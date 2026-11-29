"""编排六步实验，把各步骤的输入、控制条件与产物放在同一个入口。"""
import csv
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from . import figures
from .analysis import fertilizer_correlations, predictor_correlations
from .climate import wheat_seasons
from .data import RAIN, TEMP, YEAR, YIELD, audit_agriculture
from .descriptive import describe
from .regression import fit_model
from .robustness import run_checks


def write_table(path, header, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        writer.writerows(rows)


def run(root: Path):
    data_dir = root / "data"
    data, agriculture = audit_agriculture(data_dir)
    season, short = wheat_seasons(data_dir / "raw/climate/Xuzhou_CMFD2_wheat_seasons_1998-2024.nc")
    if not np.allclose(season, data[:, [TEMP, RAIN]], rtol=0, atol=[.000051, .000501]):
        raise ValueError("由格点复算的气候与年度主表不符，请核查月份、单位和面积权重。")
    climate = [(int(row[YEAR]), row[TEMP], values[0], row[RAIN], values[1], alt[0], alt[1])
               for row, values, alt in zip(data, season, short)]
    stages = fertilizer_correlations(data)
    predictors = predictor_correlations(data)
    model, fitted, errors = fit_model(data)
    recovered = next(row[4] for row in agriculture if row[0] == 2003)
    checks, omitted = run_checks(data, short, recovered)
    output = root / "outputs"
    output.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=output, prefix=".experiment-") as temporary:
        work = Path(temporary)
        tables = work / "tables"
        plots = work / "figures"
        tables.mkdir()
        plots.mkdir()
        write_table(tables / "01_农业原表逐年核查.csv",
                    ["收获年","年鉴单产_公斤每亩","小麦总产_吨","小麦面积_千公顷","反算单产_公斤每亩",
                     "反算减原表_公斤每亩","化肥折纯量_吨","全部农作物面积_千公顷","区域施肥强度_折纯公斤每亩"], agriculture)
        write_table(tables / "01_生长季气候逐年核查.csv",
                    ["收获年","主表均温_℃","格点均温_℃","主表降水_mm","格点降水_mm","截至5月均温_℃","截至5月降水_mm"], climate)
        write_table(tables / "02_四项指标描述统计.csv",
                    ["指标","单位","年数","平均","中位数","样本标准差","最低值年份","最低值","最高值年份","最高值"], describe(data))
        write_table(tables / "03及04_单产与三项指标相关.csv",
                    ["单产与以下指标","年数","原始相关","控制其余两项","再控制线性年份趋势"], predictors)
        write_table(tables / "施肥强度与小麦单产_分段相关.csv",
                    ["起始年","结束年","样本数","原始相关","控制均温和降水","再控制线性年份趋势"], stages)
        write_table(tables / "04_全期多元回归.csv",
                    ["变量及单位","年数","残差自由度","系数","HAC标准误_滞后1","95%区间下限","95%区间上限","方差膨胀因子"], model)
        write_table(tables / "04_回归诊断.csv", ["收获年","实际单产","拟合单产","残差"],
                    zip(data[:, YEAR].astype(int), data[:, YIELD], fitted, errors))
        write_table(tables / "06_稳健性对照.csv",
                    ["检验","收获年范围","基准设定","替代设定","基准偏相关","替代偏相关","替代减基准"], checks)
        write_table(tables / "06_逐年剔除.csv",
                    ["剔除年份","全27年气候及趋势调整偏相关","剔除后26年偏相关"], omitted)
        figures.setup()
        figures.trends(data, plots)
        figures.scatters(data, plots)
        figures.regression_diagnostics(data, fitted, errors, plots)
        # 先完整生成全部结果，再逐文件替换。保留其他手工资料。
        for group in (tables, plots):
            dest = output / group.name
            dest.mkdir(exist_ok=True)
            for file in group.iterdir():
                os.replace(file, dest / file.name)
    for start, end, n, raw, climate_r, trend in stages:
        print(f"{start}—{end}（{n}年）  {raw:+.2f}  {climate_r:+.2f}  {trend:+.2f}")
    print(f"完成6步实验。表格与图片见 {output}")
