#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""内容一 · v6 重构评测 harness：解析器输出 -> 三指标 + 静默率（按条件拆分）。

评的是「解析器交上来的表」——原样比、原样建库，**不做任何修复**。
修复引擎的输出只是另一种输入文件，同口径再跑一遍即得修复增量。

口径与 out/error_price.json（utils/inject_errors.py）严格对齐：
  * cell_f1   strict 逐格，空 cell 不计 tp/fp/fn（复制自 inject_errors.cell_f1）
  * make_db   SQLite 类型按位置取 gold types，白名单外一律 TEXT（复制自 inject_errors.make_db）
  * 静默错率  (有结果 - 答对) / 有结果；执行错/窗口内无答案不计对错
  * gold 自己跑不动的题（整数溢出等）整题剔除，不记解析器账上

三指标（一个对一种失败模式，必须同报）：
  ① cell_f1   逐格像不像，分母 = gold 全格（价目表同口径）
  ② restore   nrow_eq ∧ ncol_eq（表级还原；行数含表头行，即「交上来的整张表」）
  ③ exec      可执行率：gold 问题在该表所建库上的结果集等价率
      fact 电池  v5 真实题目（BIRD/Spider 导出；120/136 表有题，共 1,320 道），
                 标准答案在 v6 gold 窗口上重算；判分用数值容差的结果集等价
                 （rank/aggregation/comparison 一视同仁，行序不敏感）
      probe 电池 每表明细探针，直接实例化三道闸门：
                 C1 COUNT(*) = 数据行数 / C2 SUM(数值列) = gold / C3 分组列字面可查
另报：
  cell_acc   严格位准（错配计入错误）。**cell_f1 有盲区**：两侧都非空的错配
             不计入任何桶，密集表整体错行一格时 fp=0、cell_f1 虚高（实测
             no_header 档 cell_f1=.978 而 cell_acc=.32）——两者必须同报，
             这也是「单一指标不够」的又一实证。
  n_tables / 多表率：一张表被交成几个 fragment（未合并的直接信号）。

「交上来的表」的取法（face value）：第 0 行 = 表头（列名），其余 = 数据行，
ragged 行按表头列数补空/截断。表头错、缺表头、列名不可引用，全部真实反映到
C3 与 cell_f1 上——这正是要量的东西。输入缺失的 (doc, cond) 记 0 分。

输入格式（--fmt）：
  json  {"docs": {doc_id: {cond: [table, ...]}}}   table = [[cell, ...], ...]
        也接受 {doc_id: [table, ...]}（该 doc 的五条件共用同一份输出）
  html  同上，table 为 HTML 字符串（parse_html_table 展开 rowspan/colspan）
  md    同上，table 为 markdown 管道表字符串
  --synthetic NAME  内置合成档（冒烟用，不需要真解析器）：
      oracle       完美输出（必须全 1.0）
      drop_last    丢最后一页（≈价目表 E3）
      shift_cols   续页所有值右移一列补空（≈价目表 E4 原式）
      hdr_repeat   每页重印表头且不去重（≈E1）
      no_header    输出不含表头行（行整体错一格；cell_f1 盲区演示）
      split_pages  按页交 4 个 fragment（未合并）
      empty_key    续页键列留空（P2 的「诚实」解析器行为）

用法：
    python utils/eval_v6.py --synthetic oracle
    python utils/eval_v6.py --input out/eval_v6_mineru.json --fmt json --name mineru
    python utils/eval_v6.py --input out/x.json --fmt html --limit 40
      # 默认不传 --split 即全量 680 篇（= 内容一口径：所有源表都是评测集）
      # --split 仅供内容二的库级隔离使用
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import re
import sqlite3
import sys
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent
V6 = BASE / "dataset_v6"
FACTS = BASE / "dataset_sql_v5" / "facts_verified.json"
NUMTY = ("INTEGER", "REAL", "NUMERIC")


# ------------------------------------------------------------ 口径（复制自 inject_errors）
def cell_f1(bad, gold, m):
    """位置严格比对；越界补空。插入/删除行会让后续整体错位 —— 这正是结构损失。"""
    tp = fp = fn = 0
    for i in range(max(len(bad), len(gold))):
        b = bad[i] if i < len(bad) else []
        g = gold[i] if i < len(gold) else []
        for j in range(m):
            bv = b[j] if j < len(b) else None
            gv = g[j] if j < len(g) else None
            be = bv is None or str(bv).strip() == ""
            ge = gv is None or str(gv).strip() == ""
            if not be and not ge and str(bv).strip() == str(gv).strip():
                tp += 1
            elif not be and ge:
                fp += 1
            elif be and not ge:
                fn += 1
    P = tp / max(1, tp + fp)
    Rc = tp / max(1, tp + fn)
    return 2 * P * Rc / max(1e-9, P + Rc)


def make_db(rows, cols, types, tname):
    con = sqlite3.connect(":memory:")
    defs = []
    for i, c in enumerate(cols):
        ty = (types[i] if i < len(types) else "TEXT") or "TEXT"
        if ty.upper() not in ("INTEGER", "REAL", "TEXT", "NUMERIC", "BLOB"):
            ty = "TEXT"
        defs.append('"%s" %s' % (str(c).replace('"', ""), ty))
    con.execute('CREATE TABLE "%s" (%s)' % (tname, ", ".join(defs)))
    if rows:
        con.executemany('INSERT INTO "%s" VALUES (%s)'
                        % (tname, ", ".join("?" * len(cols))), rows)
    con.commit()
    return con


def cell_txt(v):
    if v is None:
        return ""
    if isinstance(v, float):
        if math.isinf(v) or math.isnan(v):
            return repr(v)
        if v == int(v):
            return str(int(v))
    return str(v).strip()


def rows_eq(a, b):
    """结果集等价：等长、逐格相等（数值走容差，防 float SUM 位序敏感误报）。"""
    if len(a) != len(b):
        return False
    for x, y in zip(a, b):
        sx, sy = cell_txt(x), cell_txt(y)
        if sx == sy:
            continue
        try:
            fx, fy = float(sx), float(sy)
        except ValueError:
            return False
        if abs(fx - fy) > max(1e-6, abs(fy) * 1e-9):
            return False
    return True


def res_eq(ra, rb):
    """排序后多重集相等（行序不敏感）。"""
    A = sorted(tuple(cell_txt(v) for v in r) for r in ra)
    B = sorted(tuple(cell_txt(v) for v in r) for r in rb)
    return len(A) == len(B) and all(rows_eq(x, y) for x, y in zip(A, B))


def cell_acc(bad, gold, m):
    """严格位准：gold 非空格中位置也对得上的比例（错配计入错误）。

    补 cell_f1 的盲区：cell_f1 只计 tp/fp(有值对空)/fn(空对有值)，
    两侧都非空的错配不可见 —— 密集表整体错行一格时 fp=0，cell_f1 虚高
    （实测 no_header 合成档 cell_f1=.978 而 cell_acc=.32）。两者同报。
    """
    tot = tp = 0
    for i in range(len(gold)):
        g = gold[i]
        b = bad[i] if i < len(bad) else []
        for j in range(m):
            gv = g[j] if j < len(g) else None
            if gv is None or str(gv).strip() == "":
                continue
            tot += 1
            bv = b[j] if j < len(b) else None
            if bv is not None and str(bv).strip() == str(gv).strip():
                tp += 1
    return tp / max(1, tot)


def fit(rows, w):
    """ragged 行按宽 w 补空/截断（sqlite INSERT 要求严格等长）。"""
    return [[("" if c is None else str(c)) for c in (list(r)[:w] + [""] * w)[:w]]
            for r in rows]


# ------------------------------------------------------------ 输入适配
def grid_from_json(t):
    return [[("" if c is None else str(c)) for c in r] for r in t] or None


def grid_from_html(t):
    sys.path.insert(0, str(BASE / "utils"))
    try:
        from repair_schema import parse_html_table
    except ImportError:
        return None
    g, _ = parse_html_table(t)
    return [[("" if c is None else str(c)) for c in r] for r in g] if g else None


MD_SEP = re.compile(r"^[\s:|-]+$")


def grid_from_md(t):
    rows = []
    for line in t.splitlines():
        s = line.strip()
        if not s.startswith("|"):
            continue
        cells = [c.strip() for c in s.strip("|").split("|")]
        if cells and all(MD_SEP.match(c) for c in cells):
            continue
        rows.append(cells)
    return rows or None


ADAPTER = {"json": grid_from_json, "html": grid_from_html, "md": grid_from_md}


# ------------------------------------------------------------ 合成档（冒烟用）
def synth(name, gold):
    cols = list(gold["cols"])
    rows = [list(r) for r in gold["rows"]]
    rpp = max(1, int(gold["rows_per_page"]))
    m = len(cols)
    head = [list(cols)]
    pages = max(1, math.ceil(len(rows) / rpp))
    if name == "oracle":
        return [head + rows]
    if name == "drop_last":
        return [head + rows[:rpp * (pages - 1)]]
    if name == "shift_cols":
        out = list(head)
        for i in range(pages):
            out.extend([[None] + r[:m - 1] if i > 0 else r
                        for r in rows[i * rpp:(i + 1) * rpp]])
        return [out]
    if name == "hdr_repeat":
        out = list(head)
        for i in range(pages):
            if i > 0:
                out.append(list(cols))
            out.extend(rows[i * rpp:(i + 1) * rpp])
        return [out]
    if name == "no_header":
        return [list(rows)]
    if name == "split_pages":
        tabs = []
        for i in range(pages):
            sl = rows[i * rpp:(i + 1) * rpp]
            if sl:
                tabs.append(head + sl)
        return tabs
    if name == "empty_key":
        out = list(head)
        for i in range(pages):
            for r in rows[i * rpp:(i + 1) * rpp]:
                r2 = list(r)
                if i > 0:
                    r2[0] = ""
                out.append(r2)
        return [out]
    raise SystemExit("unknown synthetic: " + name)


# ------------------------------------------------------------ 探针生成
def probes_for(gold):
    """C1/C2/C3 明细探针：[(gate, sql)]，标准答案在 gold 库上跑。"""
    cols = gold["cols"]
    rows = gold["rows"]
    n = len(rows)
    types = [str(t).upper() for t in gold["types"]]
    tname = gold["table"]
    out = [("c1", 'SELECT COUNT(*) FROM "%s"' % tname)]
    nums = [j for j in range(len(cols)) if j < len(types) and types[j] in NUMTY]
    nums.sort(key=lambda j: -sum(1 for r in rows if str(r[j]).strip() != ""))
    for j in nums[:4]:
        out.append(("c2", 'SELECT SUM("%s") FROM "%s"'
                    % (cols[j].replace('"', ""), tname)))
    picked = 0
    for j in range(len(cols)):
        if picked >= 3:
            break
        if j < len(types) and types[j] in NUMTY:
            continue
        cnt = collections.Counter(str(r[j]).strip() for r in rows
                                  if str(r[j]).strip() != "")
        if not cnt:
            continue
        val, c = cnt.most_common(1)[0]
        if c < 2 or c > n // 2:
            continue
        out.append(("c3", "SELECT COUNT(*) FROM \"%s\" WHERE \"%s\" = '%s'"
                    % (tname, cols[j].replace('"', ""), val.replace("'", "''"))))
        picked += 1
    return out


# ------------------------------------------------------------ 单 (doc, cond) 评分
def eval_pair(gold, tables, facts, gold_res, probe_spec, multi="best"):
    """gold_res: {sql: gold 结果}（facts 与 probes 的 SQL 都在里面）。"""
    m = len(gold["cols"])
    gold_grid = [list(gold["cols"])] + [list(r) for r in gold["rows"]]
    st = dict(cell_f1=0.0, cell_acc=0.0, nrow_eq=0, ncol_eq=0, restore=0,
              n_tables=len(tables),
              n_q=0, ok=0, exec_err=0, null=0,
              c1=[0, 0], c2=[0, 0], c3=[0, 0])
    ftype = []
    if not tables:
        for f in facts:
            if gold_res.get(f["sql"]) is not None:
                st["n_q"] += 1
        for gt, sql in probe_spec:
            if gold_res.get(sql):
                st[gt][1] += 1
        return st, ftype

    n_submit = len(tables)
    if multi == "concat":
        # 整份提交：把所有碎片按顺序拼成一张表（各自的表头行都算数据行）
        merged = []
        for t in tables:
            merged.extend([list(r) for r in t])
        tables = [merged] if merged else []
        if not tables:
            return st, ftype

    best, bf = None, -1.0
    for t in tables:
        f1 = cell_f1(t, gold_grid, m)
        if f1 > bf:
            bf, best = f1, t
    st["cell_f1"] = bf
    st["cell_acc"] = cell_acc(best, gold_grid, m)
    st["nrow_eq"] = int(len(best) == len(gold_grid))
    st["ncol_eq"] = int(bool(best) and all(len(r) == m for r in best))
    # 表级还原 = 结构判定：必须恰好提交 1 张表，且行/列数都对
    if n_submit != 1:
        st["nrow_eq"] = 0
        st["ncol_eq"] = 0
    st["restore"] = int(n_submit == 1 and st["nrow_eq"] and st["ncol_eq"])

    names = [str(c) for c in best[0]]
    body = fit(best[1:], len(names))
    try:
        con = make_db(body, names, gold["types"], gold["table"])
    except Exception:
        for f in facts:
            if gold_res.get(f["sql"]) is None:
                continue
            st["n_q"] += 1
            st["exec_err"] += 1
            ftype.append((f.get("reasoning_type") or "?", False))
        for gt, sql in probe_spec:
            if gold_res.get(sql):
                st[gt][1] += 1
        return st, ftype

    for f in facts:
        gres = gold_res.get(f["sql"])
        if gres is None:
            continue                      # gold 自己跑不动，题目在该表上无效
        st["n_q"] += 1
        try:
            pres = con.execute(f["sql"]).fetchall()
        except Exception:
            st["exec_err"] += 1
            ftype.append((f.get("reasoning_type") or "?", False))
            continue
        if not gres:
            st["null"] += 1
            continue
        ok = res_eq(pres, gres)
        st["ok"] += int(ok)
        ftype.append((f.get("reasoning_type") or "?", ok))
    for gt, sql in probe_spec:
        gres = gold_res.get(sql)
        if not gres:
            continue                      # gold 跑不动或空结果：探针不适用，不计
        st[gt][1] += 1
        try:
            pres = con.execute(sql).fetchall()
        except Exception:
            continue
        st[gt][0] += int(res_eq(pres, gres))
    con.close()
    return st, ftype


# ------------------------------------------------------------ 主流程
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="")
    ap.add_argument("--fmt", default="json", choices=list(ADAPTER))
    ap.add_argument("--synthetic", default="",
                    choices=["oracle", "drop_last", "shift_cols", "hdr_repeat",
                             "no_header", "split_pages", "empty_key"])
    ap.add_argument("--name", default="")
    ap.add_argument("--facts", default=str(FACTS))
    ap.add_argument("--facts-extra", default=str(V6 / "facts_supp.json"),
                    help="补充题文件（v5 未覆盖的 v6 表）；不存在则忽略")
    ap.add_argument("--multi", default="best", choices=["best", "concat"],
                    help="多张表提交的打分口径：best=取最好一张（宽松）/ concat=整份拼接（严格）")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--conds", default="",
                    help="逗号分隔，覆盖 manifest 里的条件列表（离线构造的条件用）")
    ap.add_argument("--split", default="")
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    if not args.input and not args.synthetic:
        raise SystemExit("需要 --input 或 --synthetic")
    name = args.name or (args.synthetic or Path(args.input).stem)

    M = json.load(open(V6 / "manifest.json", encoding="utf-8"))
    docs = M["docs"]
    if args.split:
        docs = [d for d in docs if d.get("split") == args.split]
    if args.limit:
        docs = docs[:args.limit]

    facts_all = json.load(open(args.facts, encoding="utf-8"))
    by_table = collections.defaultdict(list)
    for f in facts_all:
        if f.get("sql"):
            by_table[f["source"]["table"]].append(f)

    # 补充题：v5 题库未覆盖的 v6 表（gen_facts_v6_supp.py 产出）
    n_extra = 0
    if args.facts_extra and Path(args.facts_extra).exists():
        extra = json.load(open(args.facts_extra, encoding="utf-8"))
        if isinstance(extra, dict):
            extra = extra.get("facts") or []
        for f in extra:
            if f.get("sql") and f.get("source", {}).get("table"):
                by_table[f["source"]["table"]].append(f)
                n_extra += 1

    raw = None
    adapt = None
    if args.input:
        raw = json.load(open(args.input, encoding="utf-8")).get("docs", {})
        adapt = ADAPTER[args.fmt]

    stat = collections.defaultdict(lambda: dict(
        n=0, cellf1=0.0, cellacc=0.0, nrow=0, ncol=0, restore=0, ntab=0.0, multi=0,
        n_q=0, ok=0, exec_err=0, null=0, c1=[0, 0], c2=[0, 0], c3=[0, 0]))
    by_type = collections.defaultdict(lambda: collections.defaultdict(lambda: [0, 0]))
    cover = dict(pairs=0, present=0, fact_tables=0, total_tables=0)

    for d in docs:
        doc_id = d["doc_id"]
        g = json.load(open(V6 / "gold" / (doc_id + ".json"), encoding="utf-8"))
        conds = args.conds.split(",") if args.conds else (d.get("conds") or ["base"])
        facts = by_table.get(d["uid"], [])
        cover["total_tables"] += 1
        cover["fact_tables"] += int(bool(facts))
        probe_spec = probes_for(g)
        gold_cache = {}

        def gold_run(sql, _c=gold_cache):
            if sql not in _c:
                try:
                    _c[sql] = make_db(fit(g["rows"], len(g["cols"])), g["cols"],
                                      g["types"], g["table"]).execute(sql).fetchall()
                except Exception:
                    _c[sql] = None          # gold 自己跑不动（整数溢出等）
            return _c[sql]

        gold_res = {}
        for f in facts:
            gold_res[f["sql"]] = gold_run(f["sql"])
        for _gt, sql in probe_spec:
            gold_res.setdefault(sql, gold_run(sql))

        for cond in conds:
            cover["pairs"] += 1
            tabs = None
            if raw is not None:
                v = raw.get(doc_id)
                if isinstance(v, dict):
                    t = v.get(cond)
                    tabs = [adapt(x) for x in t] if t is not None else []
                elif v is not None:
                    tabs = [adapt(x) for x in v]
                else:
                    tabs = []
            else:
                tabs = synth(args.synthetic, g)
            tabs = [t for t in (tabs or []) if t]
            if tabs:
                cover["present"] += 1
            r, ftype = eval_pair(g, tabs, facts, gold_res, probe_spec, args.multi)
            s = stat[cond]
            s["n"] += 1
            s["cellf1"] += r["cell_f1"]
            s["cellacc"] += r["cell_acc"]
            s["nrow"] += r["nrow_eq"]
            s["ncol"] += r["ncol_eq"]
            s["restore"] += r["restore"]
            s["ntab"] += r["n_tables"]
            s["multi"] += int(r["n_tables"] > 1)
            s["n_q"] += r["n_q"]
            s["ok"] += r["ok"]
            s["exec_err"] += r["exec_err"]
            s["null"] += r["null"]
            for gt in ("c1", "c2", "c3"):
                s[gt][0] += r[gt][0]
                s[gt][1] += r[gt][1]
            for ty, ok in ftype:
                by_type[cond][ty][0] += int(ok)
                by_type[cond][ty][1] += 1

    print("\n===== eval_v6: %s (%s) =====" % (name, args.fmt))
    print("cover %d/%d (doc,cond) 对有输出" % (cover["present"], cover["pairs"]))
    print("题库覆盖 %d/%d 张表（v5 出题未选中的表只进 probe 电池，不进 fact 电池）"
          % (cover["fact_tables"], cover["total_tables"]))
    if n_extra:
        print("含补充题 %d 条（gen_facts_v6_supp.py，题型与 v5 同源）" % n_extra)
    print("%-20s%5s%8s%8s%7s%7s%7s%6s%7s%7s%8s%7s%7s%6s%6s%6s"
          % ("条件", "文档", "cellF1", "位准", "行数=", "列数=", "还原",
             "表数", "多表率", "题数", "可执行", "静默", "probe", "C1", "C2", "C3"))
    out = dict(name=name, fmt=args.fmt, cover=cover, by_cond={}, by_type={})
    for cond in sorted(stat):
        s = stat[cond]
        n = max(1, s["n"])
        got = s["n_q"] - s["exec_err"] - s["null"]
        acc = s["ok"] / max(1, s["n_q"])
        silent = (got - s["ok"]) / max(1, got)
        pn = max(1, s["c1"][1] + s["c2"][1] + s["c3"][1])
        poke = (s["c1"][0] + s["c2"][0] + s["c3"][0]) / pn
        row = dict(n=s["n"], cell_f1=round(s["cellf1"] / n, 4),
                   cell_acc=round(s["cellacc"] / n, 4),
                   nrow_eq=round(s["nrow"] / n, 4), ncol_eq=round(s["ncol"] / n, 4),
                   restore=round(s["restore"] / n, 4),
                   n_tables=round(s["ntab"] / n, 3),
                   multi_rate=round(s["multi"] / n, 4),
                   n_q=s["n_q"], exec=round(acc, 4), silent=round(silent, 4),
                   exec_probe=round(poke, 4),
                   c1=round(s["c1"][0] / max(1, s["c1"][1]), 4),
                   c2=round(s["c2"][0] / max(1, s["c2"][1]), 4),
                   c3=round(s["c3"][0] / max(1, s["c3"][1]), 4))
        out["by_cond"][cond] = row
        out["by_type"][cond] = {ty: dict(n=v[1], acc=round(v[0] / max(1, v[1]), 4))
                                for ty, v in sorted(by_type[cond].items())}
        print("%-20s%5d%8.4f%8.4f%7.4f%7.4f%7.4f%6.2f%7.4f%7d%8.4f%7.4f%7.4f%6.3f%6.3f%6.3f"
              % (cond, row["n"], row["cell_f1"], row["cell_acc"], row["nrow_eq"],
                 row["ncol_eq"], row["restore"], row["n_tables"], row["multi_rate"],
                 row["n_q"], row["exec"], row["silent"], row["exec_probe"],
                 row["c1"], row["c2"], row["c3"]))

    dst = Path(args.out) if args.out else BASE / "out" / ("eval_v6_%s.json" % name)
    dst.parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(dst, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("\n-> %s" % dst)


if __name__ == "__main__":
    main()
