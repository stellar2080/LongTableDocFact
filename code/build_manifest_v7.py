#!/usr/bin/env python3
"""生成 dataset_v7/manifest.json。

v7 不重建源表元信息：uid/db/table/cols/col_types/rpp/窗口 全部沿用 v6（同源表、同窗口，
配对成立的前提）。本脚本只做两件事：
  1) 把 v6 的 conds（五条件）换成 v7 的四复合格；
  2) 从 render_log.jsonl 取每个条件的实际页数 / 列数 / 开关状态，作为可核对的落库记录。

render_log 允许有重复行（先 --ids 试渲、再全量），按 doc_id 取最后一次。
"""
import json
from collections import Counter
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent
V6 = BASE / "dataset_v6"
V7 = BASE / "dataset_v7"

CONDS_V7 = ["C12_p1p2", "C15_p1p5", "C25_p2p5", "C125_p1p2p5"]


def main():
    M6 = json.load(open(V6 / "manifest.json", encoding="utf-8"))

    log = {}
    lp = V7 / "render_log.jsonl"
    dup = 0
    for line in open(lp, encoding="utf-8"):
        line = line.strip()
        if not line:
            continue
        r = json.loads(line)
        if r.get("doc_id") in log:
            dup += 1
        log[r["doc_id"]] = r

    docs, miss, bad = [], [], []
    for d in M6["docs"]:
        did = d["doc_id"]
        r = log.get(did)
        if not r:
            miss.append(did)
            continue
        conds = r.get("conds") or {}
        absent = [c for c in CONDS_V7 if c not in conds]
        if absent or r.get("status") != "ok":
            bad.append((did, absent, r.get("status")))

        nd = dict(d)                      # uid/db/table/cols/types/rpp/window 全继承
        nd["conds"] = CONDS_V7
        nd["cond_spec"] = {c: conds[c] for c in CONDS_V7 if c in conds}
        # render_log 的 n_cols 记的是**删列前**的源表列数（C15 不删列、记的也是同一个数）。
        # 真正渲到页面上的列数 = 源列数 - 0/1。
        for c in nd["cond_spec"]:
            spec = nd["cond_spec"][c]
            spec["src_n_cols"] = spec.get("n_cols")
            spec["rendered_n_cols"] = spec["src_n_cols"] - (1 if spec.get("drop") else 0)
            spec["cols_match"] = (spec["src_n_cols"] == d["n_cols"])
        nd["pdf_ok"] = all(
            (V7 / "docs" / d["split"] / did / (c + ".pdf")).is_file() for c in CONDS_V7
        )
        docs.append(nd)

    out = {
        "version": "v7",
        "base_version": "v6",
        "note": "单现象四条件复用 v6（base/P1/P2/P5），复合四条件为本目录新增；"
                "gold 复用 dataset_v6/gold（全列口径，不派生），题目复用 v5 facts + v6 facts_supp。",
        "conds": CONDS_V7,
        "single_phase_conds": ["base", "P1_drop_header", "P2_drop_key", "P5_header_orphan"],
        "dropped_conds": {"P6_col_drift": "逐页独立检测下列宽漂移不传导为值错列（35/35 篇 PDF 文本与 base 全等）；"
                                          "该风险由注入实验 E4 覆盖"},
        "n_docs": len(docs),
        "docs": docs,
    }
    p = V7 / "manifest.json"
    json.dump(out, open(p, "w", encoding="utf-8"), ensure_ascii=False, indent=1)

    pages = Counter()
    colmis = 0
    for d in docs:
        for c, s in d["cond_spec"].items():
            pages[s["pages"]] += 1
            colmis += 0 if s["cols_match"] else 1

    print(f"docs={len(docs)}  miss={len(miss)}  bad={len(bad)}  dup_lines={dup}")
    print("页数分布:", dict(sorted(pages.items())))
    print("源列数与 v6 不符:", colmis)
    print("pdf 齐全:", sum(1 for d in docs if d["pdf_ok"]), "/", len(docs))
    for x in bad[:5]:
        print("  BAD", x)
    for x in miss[:5]:
        print("  MISS", x)
    print("->", p)


if __name__ == "__main__":
    main()
