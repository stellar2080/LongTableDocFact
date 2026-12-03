#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""内容一产物：把一张 OCR 表格块重构为「可查询结构」。

对外只有一个入口：

    from reconstruct_table import reconstruct
    rec = reconstruct(html)              # html = OCR 输出里的一个 <table>...</table>
    rec.kind                             # aggregate / text_only / toc / empty / not_table
    rec.ddl                              # CREATE TABLE 语句（可直接当 schema 喂给 LLM）
    rec.columns                          # [{"name","type","quote_required","is_num"}]
    rec.connect()                        # 内存 sqlite，双轨已建好
    rec.answerable                       # 这张表能回答哪几类问题

四个设计决定，每个都由实测支持：

1. **先分诊，再重构。** 1,681 张真实表里 37.7% 不能参与聚合（empty 17.4% /
   text_only 17.0% / not_table 3.0% / toc 0.3%）。硬重构会把版式表、签章块
   变成「建库成功但答不出」的假表，污染下游。

2. **双轨表示。** 每个数值列同时保留原值列（TEXT）与数值投影列（`<name>__num`
   REAL）。单层清洗是交易而非收益：只做值规范化，C2 求和 0.2716→0.9808，
   但 C3 字面等值 1.0000→0.8558，且 135 条失配 100% 归因「规范化改形」。

3. **列名唯一化只用后缀，不做缩写。** 原列名 41.85% 可裸写、缩写别名 84.86%，
   但 `For the six months ended 30 June` → `sixME3J` 语义全丢，冲突率 9.96%。
   引用成本应在生成侧解决（一律加双引号），不在表示侧牺牲可读性。

4. **不训练。** 三类缺口都不在「需要参数」的位置：
   - 建库失败 100% 是列名重复 → 加后缀即 100%，纯字符串操作；
   - 值格式是字符串模式（括号负数/货币/百分号）→ 规则比模型更可靠；
   - 表边界判定训了三种模型（0.68–0.77）反不如手工特征 0.8889。
   唯一有研究空间的是边界那 13.7 点，而它的缺口在语义知识，不在参数量。
"""
from __future__ import annotations

import collections
import re
import sqlite3
import unicodedata

from repair_schema import (
    TBL_RE, compose_names, dedupe, detect_header_rows, norm_value,
    parse_html_table)
from table_triage import triage

WS = re.compile(r"\s+")
FALLBACK = re.compile(r"^col_\d+$")
CUR_PRE = re.compile(r"^(HK\$|US\$|RMB|¥|\$)\s*", re.I)
BLANKISH = {"", "-", "—", "–", "n/a", "nil", "na", "不适用", "nm"}
BARE_OK = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
SQL_KEYWORDS = {
    "select", "from", "where", "group", "order", "by", "table", "index", "and",
    "or", "not", "null", "as", "on", "join", "left", "right", "inner", "outer",
    "case", "when", "then", "else", "end", "limit", "offset", "union", "all",
    "distinct", "having", "in", "is", "like", "between", "cast", "default",
    "primary", "key", "values", "insert", "update", "delete", "create", "drop",
}


def parse_num(s):
    """数值解析 —— gold 侧独立实现，故意不复用 norm_value（避免同义反复）。"""
    t = unicodedata.normalize("NFKC", str(s)).strip()
    if not t or t.lower() in BLANKISH:
        return None
    neg = False
    if t.startswith("(") and t.endswith(")"):
        neg, t = True, t[1:-1].strip()
    t = t.replace("–", "-").replace("—", "-").strip()
    t = CUR_PRE.sub("", t).strip()
    if t.endswith("%"):
        t = t[:-1].strip()
    t = t.replace(",", "").replace(" ", "")
    try:
        v = float(t)
    except ValueError:
        return None
    return -v if neg else v


def quote_required(name):
    """列名不加双引号会不会出错。生成侧据此决定 prompt 里是否强制引号。"""
    return not (BARE_OK.match(name) and name.lower() not in SQL_KEYWORDS)


def numeric_columns(body, thr=0.8):
    """哪些列该建数值投影。

    与 triage.num_cols 的口径差异是有意的：triage 用宽松阈值 0.6 回答
    「这张表能不能聚合」，重构器用 0.8 回答「这一列该不该建影子列」——
    前者宁滥勿缺（漏判会让可用表掉进 text_only），后者宁缺勿滥
    （误建影子列会让 schema 变长、并给下游一个骗人的数值列）。
    """
    if not body:
        return []
    w = max(len(r) for r in body)
    out = []
    for j in range(w):
        vals = [r[j] for r in body if j < len(r) and str(r[j]).strip()]
        eff = [v for v in vals if parse_num(v) is not None or str(v).strip().lower() not in BLANKISH]
        if len(eff) < 2:
            continue
        ok = sum(1 for v in eff if parse_num(v) is not None)
        if ok >= 2 and ok / len(eff) >= thr:
            out.append(j)
    return out


class Recon:
    """一张表的重构结果。"""

    __slots__ = ("kind", "why", "names", "base_names", "rows", "num_cols",
                 "shadow", "ddl", "columns", "nrow", "ncol", "header_rows",
                 "dropped_rows", "warnings")

    def __init__(self):
        self.warnings = []

    @property
    def usable(self):
        return self.kind in ("aggregate", "text_only")

    @property
    def answerable(self):
        return {
            "aggregate": ["count", "sum", "comparison", "lookup"],
            "text_only": ["lookup"],
        }.get(self.kind, [])

    def connect(self):
        """建内存库，返回 conn。表名固定为 t。"""
        con = sqlite3.connect(":memory:")
        con.execute(self.ddl)
        if self.rows:
            ph = ",".join("?" * len(self.names_with_shadow()))
            con.executemany('INSERT INTO "t" VALUES (%s)' % ph, self.rows)
        return con

    def names_with_shadow(self):
        return self.shadow

    def to_dict(self):
        return {k: getattr(self, k) for k in
                ("kind", "why", "names", "num_cols", "ddl", "nrow", "ncol",
                 "header_rows", "dropped_rows", "warnings")}


def reconstruct(html_or_grid, *, use_triage=True, dual=True,
                normalize_values=True, keep_header_rows=True):
    """把 OCR 的 <table> 或已解析 grid 重构成可查询结构。

    use_triage        False 时不做分诊（全部当 aggregate），用于消融
    dual              False 时只做单轨值规范化（对照组）
    normalize_values  False 时原值不动
    keep_header_rows  数据行里是否保留被识别为「额外表头」的行（默认丢弃）
    """
    if isinstance(html_or_grid, str):
        m = TBL_RE.search(html_or_grid)
        if not m:
            m = re.search(r"<table\b.*?</table>", html_or_grid, re.S | re.I)
        grid, _ = parse_html_table(m.group(0) if m else html_or_grid)
    else:
        grid = html_or_grid

    rec = Recon()
    if not grid:
        rec.kind, rec.why = "not_table", "无法解析出任何行"
        rec.names, rec.base_names, rec.shadow, rec.rows = [], [], [], []
        rec.num_cols, rec.ddl, rec.columns = [], "", []
        rec.nrow = rec.ncol = rec.header_rows = rec.dropped_rows = 0
        return rec

    info = triage(grid) if use_triage else {
        "kind": "aggregate", "why": "直接聚合（分诊关闭）",
        "h": detect_header_rows(grid), "ncol": len(grid[0])}
    rec.kind, rec.why = info["kind"], info["why"]
    rec.header_rows = info["h"]
    rec.ncol = info["ncol"]

    h = info["h"]
    base = dedupe(compose_names(grid, h, True, True))
    body_grid = grid[h:] if keep_header_rows else grid[h:]
    rec.nrow = len(body_grid)
    rec.dropped_rows = h
    rec.base_names = list(base)
    raw_rows = [[str(c) for c in (list(r) + [""] * rec.ncol)[:rec.ncol]]
                for r in body_grid]
    # 先按表宽归一，再判数值列：body 行可能比表头宽（HTML 里多出的单元格），
    # 不归一会让 num_cols 出现 j >= len(base) 的下标，后面 base[j] 直接 IndexError。
    rec.num_cols = numeric_columns(raw_rows)

    # ---- 值：原值层 / 数值投影层 ----
    if dual and rec.num_cols:
        names, shadow = [], []
        for j, nm in enumerate(base):
            names.append(nm)
            shadow.append(nm)
            if j in rec.num_cols:
                names.append(nm + "__num")
                shadow.append(nm + "__num")
        proj = {j: names.index(base[j] + "__num") for j in rec.num_cols}
        rows = []
        for r in raw_rows:
            row = []
            for j, v in enumerate(r):
                row.append(v)
                if j in rec.num_cols:
                    # 投影层走**修复链自己的** norm_value，与 gold 侧的 parse_num
                    # 是两套独立实现 —— 否则 C2 测的是同义反复。
                    nv = norm_value(v).strip()
                    try:
                        row.append(float(nv) if nv else None)
                    except ValueError:
                        row.append(None)
            rows.append(row)
        rec.names = base
    elif normalize_values:
        names = base
        proj = {}
        rows = [[norm_value(c) for c in r] for r in raw_rows]
        rec.names = list(names)
    else:
        names = base
        proj = {}
        rows = raw_rows
        rec.names = list(names)

    rec.shadow = names
    rec.rows = rows

    # ---- DDL ----
    cols, ddl_cols = [], []
    num_set = set(rec.num_cols)
    for j, nm in enumerate(base):
        cols.append({"name": nm, "type": "TEXT",
                     "quote_required": quote_required(nm),
                     "is_num": j in num_set})
        ddl_cols.append('"%s" TEXT' % nm.replace('"', '""'))
        if j in num_set and dual and proj:
            cols.append({"name": nm + "__num", "type": "REAL",
                         "quote_required": quote_required(nm + "__num"),
                         "is_num": True})
            ddl_cols.append('"%s__num" REAL' % nm.replace('"', '""'))
    rec.columns = cols
    rec.ddl = 'CREATE TABLE "t" (\n  ' + ",\n  ".join(ddl_cols) + "\n)"

    if rec.kind == "aggregate" and not rec.num_cols and use_triage:
        rec.warnings.append("分诊判为 aggregate 但重构器未找到数值列（阈值差异）")
    if any(FALLBACK.match(n) for n in base):
        rec.warnings.append("存在兜底列名 col_N：这些列不可被语义引用")
    return rec


# ---------------------------------------------------------------- 演示

def _demo(path, sample=12, side="p1", idx=0):
    import json
    with open(path) as f:
        for i, line in enumerate(f):
            if i == sample:
                d = json.loads(line)
                break
    elems = d["md_elem_list_1" if side == "p1" else "md_elem_list_2"]
    tbs = [t for e in elems if isinstance(e, str) for t in TBL_RE.findall(e)]
    rec = reconstruct(tbs[idx])
    print(f"sample={sample} {side} table#{idx}")
    print(f"  kind={rec.kind}  why={rec.why}  h={rec.header_rows}  "
          f"{rec.nrow} 行 x {rec.ncol} 列")
    print(f"  数值列={rec.num_cols}  警告={rec.warnings}")
    print(f"  DDL({len(rec.ddl)} 字符):\n{rec.ddl}")
    con = rec.connect()
    print("  COUNT(*):", con.execute('SELECT COUNT(*) FROM "t"').fetchone()[0])
    import json as _j
    elems_g = d["md_elem_list_1" if side == "p1" else "md_elem_list_2"]
    grids = [parse_html_table(t)[0] for e in elems_g if isinstance(e, str)
             for t in TBL_RE.findall(e)]
    g = grids[idx]
    hh = detect_header_rows(g)
    body = g[hh:]
    for j in rec.num_cols[:3]:
        nm = rec.names[j].replace('"', '""')
        a = con.execute('SELECT SUM("%s") FROM "t"' % nm).fetchone()[0]
        b = con.execute('SELECT SUM("%s__num") FROM "t"' % nm).fetchone()[0]
        gold = sum(v for v in (parse_num(r[j]) for r in body if j < len(r))
                   if v is not None)
        mark = "OK" if (b is not None and abs(b - gold) < 1) else "FAIL"
        print(f"  SUM {nm!r}: 原值列={a}  投影列={b}  gold={gold:,.2f}  {mark}")
    con.close()
    return rec


if __name__ == "__main__":
    import sys
    p = sys.argv[1] if len(sys.argv) > 1 else \
        "/home/zhuzhixing/data/OCRFlux-bench-cross/data.jsonl"
    _demo(p)
