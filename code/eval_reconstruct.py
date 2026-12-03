#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""内容一：重构器 vs 现成做法的对照实验（零 GPU，1,681 张真实 OCR 表）。

目前内容一只有「修前 vs 修后」，是自证。要立住贡献必须有**横向对照**：
同一个判据、同一批表，只换「列名怎么来」和「值怎么存」。

六档：
  naive        首行当表头、列名原样、值不动        = pandas.read_html / 多数 LLM 直读口径
  suffix       首行当表头 + 重名加后缀、值不动      = 「加个后缀就 100%」的工程解
  header       表头行检测 + 多级拼接 + 重名消歧、值不动
  header_norm  header + 单轨值规范化               = 我们上一轮提案，已证是交易
  ours         header + 双轨（原值列 + __num 投影）
  ours_flat    ours 但关闭分诊（全部当 aggregate）

指标（全部在同一套判据下）：
  usable       分诊判为 aggregate/text_only（能回答至少一类问题）
  build        能 CREATE + INSERT
  C1           COUNT(*) 等于数据行数
  C2           SUM(每个数值列) 等于 gold（列级平均）
  C2_silent    C2 错、但 SQL 正常返回一个非零合法数（**静默错误**，下游发现不了）
  C3           COUNT(*) WHERE 分组列 = 原文值（列名字面可引用性）
  ddl_chars    schema 长度（token 代理）

关键：**数值列集合、分组列、gold 答案全部由「真值解析」（表头行检测后的 body）
统一确定**，六档共享。差异只在表示，不在判据。
"""
from __future__ import annotations

import argparse
import collections
import json
import re
import sqlite3
import sys
import unicodedata
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE))
sys.path.insert(0, str(BASE / "utils"))

from repair_schema import (  # noqa: E402
    TBL_RE, compose_names, dedupe, detect_header_rows, norm_value,
    parse_html_table)
from table_triage import triage  # noqa: E402
from reconstruct_table import numeric_columns  # noqa: E402

PATH = "/home/zhuzhixing/data/OCRFlux-bench-cross/data.jsonl"
WS = re.compile(r"\s+")
FALLBACK = re.compile(r"^col_\d+$")
CUR = re.compile(r"^(HK\$|US\$|RMB|¥|\$)\s*", re.I)
BLANK = {"", "-", "—", "–", "n/a", "nil", "na", "不适用", "nm"}


def parse_num_gold(s):
    """gold 侧数值解析 —— 与 reconstruct_table 的 norm_value 是两套独立实现。

    故意不复用任何被测代码：C2 若在这里同义反复，1.0000 就没有意义。
    """
    t = unicodedata.normalize("NFKC", str(s)).strip()
    if not t or t.lower() in BLANK:
        return None
    neg = False
    if t.startswith("(") and t.endswith(")"):
        neg, t = True, t[1:-1].strip()
    t = t.replace("–", "-").replace("—", "-").strip()
    t = re.sub(r"^(?:HK|US)?\$|^(?:RMB|HKD|USD|CNY|NT)\s*\$?|^[¥￥]", "", t,
               flags=re.I).strip().rstrip("%").strip()
    t = t.replace(",", "").replace(" ", "")
    if re.fullmatch(r"-?\d+\.", t):
        t = t[:-1]
    elif re.fullmatch(r"-?\.\d+", t):
        t = t.replace(".", "0.", 1)
    if not re.fullmatch(r"-?\d+(\.\d+)?", t):
        return None
    v = float(t)
    return -v if neg else v


def canon(s):
    return WS.sub(" ", unicodedata.normalize("NFKC", str(s))).strip().lower()


def pick_group(body, names, num_js):
    """分组列：非数值、不同值 ≥2、且值不太长；取最高频值原文。"""
    if not body:
        return None
    w = len(names)
    best = None
    for j in range(w):
        if j in num_js or FALLBACK.match(names[j]):
            continue
        vals = [r[j] for r in body if j < len(r) and str(r[j]).strip()]
        if len(vals) < 4:
            continue
        cnt = collections.Counter(canon(v) for v in vals)
        if len(cnt) < 2:
            continue
        if max(len(v) for v in vals) > 80:
            continue
        score = len(vals) - len(cnt) * 0.5        # 倾向「值集中」的列
        if best is None or score > best[0]:
            best = (score, j, cnt.most_common(1)[0])
    if best is None:
        return None
    _, j, (gval, gcnt) = best
    raw = next(v for v in (r[j] for r in body if j < len(r)) if canon(v) == gval)
    return j, raw, gcnt


def build(names, rows):
    typ = []
    for n in names:
        typ.append('"%s" %s' % (n.replace('"', '""'),
                                "REAL" if n.endswith("__num") else "TEXT"))
    con = sqlite3.connect(":memory:")
    con.execute('CREATE TABLE "t" (%s)' % ", ".join(typ))
    if rows:
        con.executemany('INSERT INTO "t" VALUES (%s)' % ",".join("?" * len(names)),
                        rows)
    return con


def run(con, sql, args=()):
    try:
        v = con.execute(sql, args).fetchone()[0]
        return v, None
    except Exception as ex:
        return None, type(ex).__name__


VARIANTS = ["naive", "suffix", "header", "header_norm", "ours", "ours_flat"]


def make_variant(grid, variant):
    """返回 (names, rows, dual) —— 只变表示，不变判据。"""
    h_det = detect_header_rows(grid)
    if variant in ("naive", "suffix"):
        names = [WS.sub(" ", c).strip() for c in grid[0]]
        body = grid[1:]
        if variant == "suffix":
            names = dedupe(names)
        rows = [[str(c) for c in r] for r in body]
        return names, rows, False, h_det
    body = grid[h_det:]
    names = dedupe(compose_names(grid, h_det, True, True))
    rows = [[str(c) for c in r] for r in body]
    if variant in ("header", "ours", "ours_flat"):
        return names, rows, variant != "header", h_det
    if variant == "header_norm":
        return names, [[norm_value(c) for c in r] for r in body], False, h_det
    raise KeyError(variant)


def apply_dual(names, rows, num_js, on):
    if not on or not num_js:
        return names, rows
    out_names = []
    for j, nm in enumerate(names):
        out_names.append(nm)
        if num_js and j in num_js:
            out_names.append(nm + "__num")
    out = []
    for r in rows:
        row = []
        for j, v in enumerate(r):
            row.append(v)
            if j in num_js:
                # 投影层用重建器（norm_value），gold 用 parse_num_gold，两套实现
                t = norm_value(v).strip()
                try:
                    row.append(float(t) if t else None)
                except ValueError:
                    row.append(None)
        out.append(row)
    return out_names, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--path", default=PATH)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    st = {v: collections.Counter() for v in VARIANTS}
    kinds = collections.Counter()
    kind_conf = collections.Counter()      # 分诊 aggregate 但重构器无数值列
    empty_with_num = 0
    n = 0
    detail = []

    with open(args.path) as f:
        for line in f:
            d = json.loads(line)
            for key in ("md_elem_list_1", "md_elem_list_2"):
                for e in (d.get(key) or []):
                    if not isinstance(e, str):
                        continue
                    for t in TBL_RE.findall(e):
                        grid, _ = parse_html_table(t)
                        if not grid:
                            continue
                        n += 1
                        if args.limit and n > args.limit:
                            break
                        info = triage(grid)
                        kinds[info["kind"]] += 1

                        h_det = detect_header_rows(grid)
                        truth = grid[h_det:]
                        tnames = dedupe(compose_names(grid, h_det, True, True))
                        num_js = set(numeric_columns(truth))
                        if info["kind"] == "empty" and info["numeric"]:
                            empty_with_num += 1
                        if info["kind"] == "aggregate" and not num_js:
                            kind_conf["agg_no_num"] += 1
                        grp = pick_group(truth, tnames, num_js)

                        # gold（独立实现）
                        gold_sum = {}
                        for j in sorted(num_js):
                            gold_sum[j] = sum(
                                v for v in (parse_num_gold(r[j]) for r in truth if j < len(r))
                                if v is not None)

                        for variant in VARIANTS:
                            s = st[variant]
                            s["n"] += 1
                            names, rows, dual, _ = make_variant(grid, variant)
                            nm2, rw2 = apply_dual(names, rows, num_js, dual)
                            try:
                                con = build(nm2, rw2)
                            except Exception:
                                s["build_fail"] += 1
                                continue
                            s["build_ok"] += 1
                            s["ddl_chars"] += len(", ".join(nm2))
                            # 给 LLM 看的 schema 只需原值列；__num 是引擎内部投影
                            s["llm_schema"] += len(", ".join(names))

                            # C1
                            v, err = run(con, 'SELECT COUNT(*) FROM "t"')
                            s["c1_n"] += 1
                            s["c1_ok"] += int(not err and v == len(rows))

                            # C2：每个数值列一条
                            for j in sorted(num_js):
                                if j >= len(names):
                                    continue
                                col = names[j] + ("__num" if dual else "")
                                gold = gold_sum[j]
                                v, err = run(con, 'SELECT SUM("%s") FROM "t"'
                                             % col.replace('"', '""'))
                                s["c2_n"] += 1
                                if err or v is None:
                                    continue
                                if abs(float(v) - gold) <= max(1e-6, abs(gold) * 1e-6):
                                    s["c2_ok"] += 1
                                else:
                                    s["c2_wrong"] += 1
                                    if abs(float(v)) > 1e-9:
                                        s["c2_silent"] += 1   # 合法但错

                            # C3
                            if grp:
                                gj, graw, gcnt = grp
                                if gj < len(names):
                                    v, err = run(
                                        con, 'SELECT COUNT(*) FROM "t" WHERE "%s" = ?'
                                        % names[gj].replace('"', '""'), (graw,))
                                    s["c3_n"] += 1
                                    s["c3_ok"] += int(not err and v == gcnt)
                            con.close()

                        if len(detail) < 6:
                            detail.append((n, info["kind"], sorted(num_js),
                                           {j: round(gold_sum[j], 2) for j in list(sorted(num_js))[:2]}))
            if args.limit and n > args.limit:
                break

    print(f"表={n}")
    print("分诊:", dict(kinds))
    print(f"empty 但重构器认为有数值列: {empty_with_num}  "
          f"aggregate 但重构器无数值列: {kind_conf['agg_no_num']}")
    print(f"\n{'variant':<13}{'build':>7}{'C1':>8}{'C2':>8}{'C2静默':>9}{'C3':>8}"
          f"{'DDL字符':>9}{'prompt列名':>11}")
    rows_out = []
    for v in VARIANTS:
        s = st[v]
        f = lambda a, b: s[a] / max(1, s[b])
        line = (f"{v:<13}{f('build_ok','n'):>7.4f}{f('c1_ok','c1_n'):>8.4f}"
                f"{f('c2_ok','c2_n'):>8.4f}{f('c2_silent','c2_n'):>9.4f}"
                f"{f('c3_ok','c3_n'):>8.4f}{s['ddl_chars']/max(1,s['n']):>9.0f}"
                f"{s['llm_schema']/max(1,s['n']):>11.0f}")
        print(line)
        rows_out.append({"variant": v, "n": s["n"],
                         "build": round(f("build_ok", "n"), 4),
                         "c1": round(f("c1_ok", "c1_n"), 4),
                         "c2": round(f("c2_ok", "c2_n"), 4),
                         "c2_silent": round(f("c2_silent", "c2_n"), 4),
                         "c3": round(f("c3_ok", "c3_n"), 4),
                         "ddl_chars": round(s["ddl_chars"] / max(1, s["n"]), 1),
                         "llm_schema_chars": round(s["llm_schema"] / max(1, s["n"]), 1),
                         "c2_n": s["c2_n"], "c3_n": s["c3_n"]})

    print(f"\n计数: C2 列级样本 "
          f"{st['ours']['c2_n']}  C3 表级样本 {st['ours']['c3_n']}")
    print("\n样例 gold:")
    for x in detail:
        print("  ", x)

    if args.out:
        with open(args.out, "w") as f:
            json.dump({"tables": n, "kinds": dict(kinds), "variants": rows_out,
                       "empty_with_num": empty_with_num,
                       "agg_no_num": kind_conf["agg_no_num"]}, f,
                      ensure_ascii=False, indent=1)
        print(f"\n-> {args.out}")


if __name__ == "__main__":
    main()
