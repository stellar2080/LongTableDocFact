#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""为 v6 中「v5 未出题」的表补充题目（纯程序化，零 LLM 成本）。

复用 generate_facts_sql / generate_facts_v2 的三个题型构造函数
（``_aggregation`` / ``_comparison`` / ``_rank``），保证与现有 2,734 题
同源同形：

    aggregation  SELECT SUM(col) | COUNT(*) ... WHERE gcol = val      单行
    rank         SELECT gcol, SUM(col) ... GROUP BY gcol ORDER BY 2 DESC LIMIT 1
    comparison   SELECT gcol, SUM(col) | COUNT(*) ... GROUP BY gcol   多行

与 v5 的唯一差别：候选挖掘用 **v6 gold 窗口的真值**（cols/rows）与 base
条件的**真实分页**（``layouts["base"]``）计算 evidence 跨页数 k。v6 的页宽
与每页行数与 v5 不同，直接沿用 v5 的 k 会算错。

写出的补充题只覆盖「facts_verified.json 里 0 题」的表，字段为 eval_v6
所需的最小集 + 可复算的 evidence 信息（不做负样本/blind baseline）。

    python utils/gen_facts_v6_supp.py --stats          # 只报产量
    python utils/gen_facts_v6_supp.py                  # 写出 facts_supp.json
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import random
import sqlite3
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from generate_facts_sql import (                      # noqa: E402
    TableSpec, md_cell, num, fmt_num, numeric_cols, summable_cols,
    group_stats, pick_difficulty, agg_phrase,
    _comparison, _aggregation,
)
from generate_facts_v2 import _rank                   # noqa: E402

ROOT = Path("/home/zhuzhixing/code/LongTableDocFact")
V6 = ROOT / "dataset_v6"
FACTS = ROOT / "dataset_sql_v5" / "facts_verified.json"

# v5 在 v6 子集上的观测配比 aggregation .673 / rank .173 / comparison .153
# 注意：不能把 13 个 aggregation 堆在序列前面——每表只取 per_doc（默认 11）条，
# 前缀全 agg 会让 rank/comparison 永远拿不到机会（实测踩过：rank 掉到 0）。
RATIO = dict(aggregation=0.673, rank=0.173, comparison=0.153)


def interleave(counts):
    """把各类型的配额按比例摊平成一个交错序列。"""
    items = []
    for t, n in counts.items():
        for i in range(n):
            items.append((i / max(1, n), t))
    items.sort()
    return [t for _, t in items]


def build_db(g):
    con = sqlite3.connect(":memory:")
    cols = g["cols"]
    con.execute('CREATE TABLE "%s" (%s)' % (
        g["table"], ", ".join('"%s"' % str(c).replace('"', '""') for c in cols)))
    con.executemany('INSERT INTO "%s" VALUES (%s)' % (
        g["table"], ",".join("?" * len(cols))),
        [["" if v is None else v for v in r] for r in g["rows"]])
    con.commit()
    return con


def frag_of_row_base(g):
    """row index -> page number, from layouts['base']."""
    out = {}
    for pg in g["layouts"]["base"]:
        for j in range(pg["lo"], pg["hi"]):
            out[(0, j)] = pg["page"]
    return out


def mine_candidates(sp, fr):
    """v5 ``mine()`` 的候选口径：distinct 2..80、组内 >=3 行、跳过连续数值列。"""
    allowed = set(sp.usable())
    numc = [c for c in numeric_cols(sp.cols, sp.rows) if c in allowed]
    out = []
    for gcol in range(len(sp.cols)):
        if gcol not in allowed:
            continue
        distinct = {md_cell(r[gcol]) for r in sp.rows if md_cell(r[gcol])}
        if not (2 <= len(distinct) <= 80):
            continue
        # 连续数值列当分组键会问出「Agriculture = 5.2 的记录」这种机器题
        if gcol in numc and any("." in d and not d.endswith(".0") for d in distinct):
            continue
        gs = group_stats(sp, gcol, fr, 0)
        for val, (cnt, segs) in gs.items():
            if cnt < 3:
                continue
            k = len(segs)
            diff = pick_difficulty(k)
            if diff is None:
                continue
            out.append(dict(si=0, gcol=gcol, val=val, cnt=cnt,
                            segs=sorted(segs), k=k, diff=diff, numc=numc,
                            _frag_of_row=fr))
    return out


def verify(con, f):
    """SQL 必须可执行、形状正确、答案与结果一致。"""
    try:
        rows = con.execute(f["sql"]).fetchall()
    except Exception:
        return False
    if not rows:
        return False
    t = f["type"]
    if t == "rank":
        if len(rows) != 1:
            return False
        return md_cell(rows[0][0]) == md_cell(f["answer"])
    if t == "aggregation":
        if len(rows) != 1:
            return False
        chk = f.get("check") or {}
        got, want = rows[0][0], f["answer"]
        if chk.get("kind") == "count":
            try:
                return int(got) == int(want)
            except Exception:
                return False
        a, b = num(str(got)), num(str(want))
        return a is not None and b is not None and abs(a - b) <= 1e-6 * max(1.0, abs(b))
    if t == "comparison":
        chk = f.get("check") or {}
        g1_, g2_ = chk.get("groups") or [None, None]
        vals = {md_cell(r[0]): r[1] for r in rows}
        if g1_ not in vals or g2_ not in vals:
            return False
        a, b = num(str(vals[g1_])), num(str(vals[g2_]))
        if a is None or b is None or a == b:
            return False
        win = g1_ if a > b else g2_
        return md_cell(win) == md_cell(f["answer"])
    return False


def whole_table_facts(sp, con, max_n=4):
    """无分组列的表只能用「全表聚合」：不带 WHERE。

    这类题不考筛选，但**必须读完全部页才能算对**（少一页 SUM/COUNT 就变），
    所以对跨页结构损伤依然敏感；单列为 shape='whole_table' 便于分开统计。
    """
    numc = [c for c in numeric_cols(sp.cols, sp.rows)]
    sc = [c for c in summable_cols(sp, numc)]
    out = []
    sql = 'SELECT COUNT(*) FROM "%s"' % sp.name.replace('"', '""')
    out.append(dict(type="aggregation", shape="whole_table",
                    question="How many %s records are there?" % sp.name,
                    answer=str(len(sp.rows)), sql=sql,
                    claim="The number of %s records is %d." % (sp.name, len(sp.rows)),
                    check=dict(kind="count_all"), segs=[]))
    for c in sc[:max_n - 1]:
        vals = [num(r[c]) for r in sp.rows]
        vals = [v for v in vals if v is not None]
        if len(vals) < 3:
            continue
        total = sum(vals)
        col = sp.cols[c]
        sql = 'SELECT SUM("%s") FROM "%s"' % (col.replace('"', '""'),
                                             sp.name.replace('"', '""'))
        out.append(dict(type="aggregation", shape="whole_table",
                        question="What is the total %s in %s?" % (
                            agg_phrase(col), sp.name),
                        answer=fmt_num(total), sql=sql,
                        claim="The total %s in %s is %s." % (
                            agg_phrase(col), sp.name, fmt_num(total)),
                        check=dict(kind="sum_all", agg_col=col), segs=[]))
    keep = []
    for f in out:
        try:
            rows = con.execute(f["sql"]).fetchall()
        except Exception:
            continue
        if not rows or len(rows) != 1:
            continue
        if f["check"]["kind"] == "count_all":
            if int(rows[0][0]) == int(f["answer"]):
                keep.append(f)
        else:
            a, b = num(str(rows[0][0])), num(f["answer"])
            if a is not None and b is not None and abs(a - b) <= 1e-6 * max(1.0, abs(b)):
                keep.append(f)
    return keep


def gen_doc(g, per_doc, rng, stats_only=False, fill_no_candidate=True):
    uid = g["uid"]
    sp = TableSpec(uid, g["cols"], g["rows"])
    fr = frag_of_row_base(g)
    cands = mine_candidates(sp, fr)
    n_pages = len(g["layouts"]["base"])
    if not cands:
        if not fill_no_candidate:
            return [], "no_candidate"
        con = build_db(g)
        raw = whole_table_facts(sp, con, max_n=min(4, per_doc))
        con.close()
        out = []
        for i, f in enumerate(raw):
            out.append(dict(
                fact_id="supp_%s_f%03d" % (g["doc_id"], i),
                split=g["split"],
                reasoning_type=f["type"],
                shape="whole_table",
                question=f["question"],
                answer=str(f["answer"]),
                fact=f.get("claim") or "",
                sql=f["sql"],
                check=f.get("check") or {},
                evidence_segments=n_pages,
                evidence_segment_ids=list(range(1, n_pages + 1)),
                evidence_share=1.0,
                difficulty="easy",
                source=dict(table=uid, canon=uid, spec=1, col=None),
                supp=True,
            ))
        return out, ("whole_table" if out else "no_fact")

    rng.shuffle(cands)
    # 优先取 multi-fragment（更接近真实跨页阅读），再补 single
    km = [c for c in cands if c["k"] >= 2]
    k1 = [c for c in cands if c["k"] == 1]
    picked = (km + k1)[:per_doc * 3]          # 多挖一些，留给验证淘汰

    con = build_db(g)
    facts, seen, used = [], set(), set()

    # 按题型配额分配，每种类型独立扫候选：先按顺序碰到失败就降级会让
    # rank/comparison 被 aggregation 吃掉（实测 rank 掉到 9%，v5 是 17%）。
    nr = max(1, round(per_doc * RATIO["rank"]))
    nc = max(1, round(per_doc * RATIO["comparison"]))
    queue = interleave({"aggregation": max(0, per_doc - nr - nc),
                        "rank": nr, "comparison": nc})

    for want in queue:
        if len(facts) >= per_doc:
            break
        for c in picked:
            key = (c["gcol"], c["val"])
            if key in used:
                continue
            try:
                if want == "aggregation":
                    f = _aggregation(sp, dict(c), c["gcol"], c["numc"], rng)
                elif want == "rank":
                    f = _rank(sp, dict(c), rng)
                else:
                    f = _comparison(sp, dict(c), c["gcol"], c["numc"], rng)
            except Exception:
                f = None
            if not (f and f["sql"] not in seen and verify(con, f)):
                continue
            used.add(key)
            seen.add(f["sql"])
            facts.append(dict(
                fact_id="supp_%s_f%03d" % (g["doc_id"], len(facts)),
                split=g["split"],
                reasoning_type=f["type"],
                shape="filtered",
                question=f["question"],
                answer=str(f["answer"]),
                fact=f.get("claim") or "",
                sql=f["sql"],
                check=f.get("check") or {},
                evidence_segments=c["k"],
                evidence_segment_ids=list(f.get("segs") or c["segs"]),
                evidence_share=round(c["k"] / max(1, n_pages), 4),
                difficulty=c["diff"],
                source=dict(table=uid, canon=uid, spec=1, col=sp.cols[c["gcol"]]),
                supp=True,
            ))
            break
    con.close()
    kind = "ok" if facts else "no_fact"
    return facts, kind


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--gold", default=str(V6 / "gold"))
    ap.add_argument("--facts", default=str(FACTS))
    ap.add_argument("--out", default=str(V6 / "facts_supp.json"))
    ap.add_argument("--per-doc", type=int, default=11)
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--only-missing", action="store_true", default=True)
    ap.add_argument("--no-fill", dest="fill", action="store_false", default=True,
                    help="不给无分组列的表生成全表聚合题")
    ap.add_argument("--stats", action="store_true")
    args = ap.parse_args(argv)

    covered = set()
    if args.only_missing:
        for f in json.load(open(args.facts, encoding="utf-8")):
            covered.add(f["source"]["table"])

    docs = []
    for fn in sorted(os.listdir(args.gold)):
        g = json.load(open(os.path.join(args.gold, fn), encoding="utf-8"))
        if args.only_missing and g["uid"] in covered:
            continue
        docs.append(g)

    rng = random.Random(args.seed)
    out, kinds = [], collections.Counter()
    print("targets: %d docs (v5 未出题)" % len(docs))
    print("%-36s %5s %5s %6s %6s %5s %5s" %
          ("uid", "cand", "rows", "agg", "rank", "cmp", "n"))
    for g in docs:
        sp = TableSpec(g["uid"], g["cols"], g["rows"])
        n_cand = len(mine_candidates(sp, frag_of_row_base(g)))
        facts, kind = gen_doc(g, args.per_doc, rng, fill_no_candidate=args.fill)
        kinds[kind] += 1
        c = collections.Counter(f["reasoning_type"] for f in facts)
        print("%-36s %5d %5d %6d %6d %5d %5d" % (
            g["uid"], n_cand, len(g["rows"]),
            c["aggregation"], c["rank"], c["comparison"], len(facts)))
        out.extend(facts)

    c = collections.Counter(f["reasoning_type"] for f in out)
    sh = collections.Counter(f.get("shape", "filtered") for f in out)
    print("\ntotal %d facts | %s | shape %s | docs %s" % (
        len(out), dict(c), dict(sh), dict(kinds)))
    if args.stats:
        return 0

    payload = dict(
        meta=dict(generator="utils/gen_facts_v6_supp.py",
                  seed=args.seed, per_doc=args.per_doc,
                  n_facts=len(out), mix=dict(c),
                  note=("只补 v5 题库未覆盖的 v6 表；题型构造函数与 v5 同源"
                        "（generate_facts_sql/_aggregation,_comparison + "
                        "generate_facts_v2/_rank）；evidence 按 v6 base 分页"
                        "实测；未生成负样本与 blind baseline。")),
        facts=out)
    Path(args.out).write_text(json.dumps(payload, ensure_ascii=False, indent=1),
                              encoding="utf-8")
    print("->", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
