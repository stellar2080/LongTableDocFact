#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""内容一：把 v5 导出成**文档级碎片序列**，供序列重构算法（CASR）使用。

为什么需要这一步：`boundary_merge` 用的是 pair 级数据（425 对，每篇 1.1 对），
只能做「相邻两段是不是同一张表」的独立二分类。序列级算法（区间打分 + 全局 DP）
需要一篇文档内**完整有序**的碎片链和它的 gold 划分。

输入  dataset_sql_v5/documents/{doc}.meta.json   segments + gold_table_partition
      dataset_sql_v5/documents/{doc}.json        每段文本（markdown 表 / 噪声 / 表题）
输出  out/v5_seq.json

每条记录：
  doc, split, hazards, n_frag,
  frags[i] = {seg,page,panel,spec,hsplit,header,cols,n_rows,head(3 行),tail(3 行),first_col}
  gaps[i]  = f_i 与 f_{i+1} 之间的非表段文本（表题门控依赖它），长度 n-1
  y[i]     = 1 表示 f_i 与 f_{i+1} 属于同一张表（同一 spec），长度 n-1
  mask[i]  = 1 表示该相邻对**参与评价**；0 表示跳过

关于 mask（重要）：横向并排表（hsplit）在 v5 里的 gold 是「面板拆分」，
纵向算子本就不该合并它们。所以：
  - 同属一张 hsplit 表的相邻对 → mask=0（gold 不支持纵向合并，不计分）
  - 一张 hsplit 表与邻居（别的表）的相邻对 → mask=1，y=0（正常负例）
这样横向数据变成合法负例，而不是被整篇丢掉 —— 按文档丢掉会损失 355/512 篇。
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent
WS = re.compile(r"\s+")


def parse_md(text: str, cols):
    """markdown 表 -> (rows, n_rows)。跳过渲染出来的表头行与分隔行。"""
    rows = []
    for ln in (text or "").splitlines():
        ln = ln.strip()
        if not ln.startswith("|"):
            continue
        cells = [c.strip() for c in ln.strip("|").split("|")]
        if all(re.fullmatch(r":?-{2,}:?", c or "-") for c in cells):
            continue
        rows.append(cells)
    if not rows:
        return [], 0
    if cols and len(rows[0]) == len(cols) and all(
            WS.sub("", a).lower() == WS.sub("", b).lower() for a, b in zip(rows[0], cols)):
        rows = rows[1:]
    return rows, len(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="dataset_sql_v5")
    ap.add_argument("--out", default="out/v5_seq.json")
    args = ap.parse_args()

    B = Path(args.data)
    docs = []
    skipped = {"bad": 0, "single": 0}

    for mp in sorted(B.glob("documents/*.meta.json")):
        try:
            m = json.load(open(mp))
            raw = json.load(open(mp.with_name(mp.name.replace(".meta.json", ".json"))))
        except Exception:
            skipped["bad"] += 1
            continue

        segs = m["segments"]
        frags, gaps, pending = [], [], []
        for i, s in enumerate(segs):
            text = raw[i] if i < len(raw) else ""
            if s.get("kind") == "table":
                if frags:
                    gaps.append(" ".join(pending))
                pending = []
                cols = s.get("cols") or []
                rows, nr = parse_md(text, cols)
                frags.append({
                    "seg": s.get("seg"), "page": s.get("page"), "panel": s.get("panel"),
                    "spec": s.get("spec"), "header": bool(s.get("header")),
                    "cols": cols, "n_rows": nr,
                    "head": rows[:3], "tail": rows[-3:] if rows else [],
                    "first_col": [r[0] for r in rows if r],
                })
            else:
                pending.append(WS.sub(" ", (text or "")).strip())

        if len(frags) < 2:
            skipped["single"] += 1
            continue

        # 一张表若出现 panel>0 的碎片，说明它是横向并排拆出来的
        hsplit_specs = {f["spec"] for f in frags
                        if f["panel"] is not None and f["panel"] > 0}
        for f in frags:
            f["hsplit"] = f["spec"] in hsplit_specs

        y, mask = [], []
        for i in range(len(frags) - 1):
            a, b = frags[i], frags[i + 1]
            same = a["spec"] == b["spec"]
            y.append(1 if same else 0)
            mask.append(0 if (same and a["hsplit"]) else 1)

        docs.append({
            "doc": m["doc"], "split": m.get("split"),
            "hazards": sorted(set(m.get("hazards") or [])),
            "n_frag": len(frags), "frags": frags, "gaps": gaps + [""],
            "y": y, "mask": mask,
            "n_tables": len(m.get("tables") or []),
            "n_hsplit_tab": len(hsplit_specs),
        })

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump({"docs": docs}, open(args.out, "w"), ensure_ascii=False)

    import statistics as st
    n_pair = sum(len(d["y"]) for d in docs)
    n_eval = sum(sum(d["mask"]) for d in docs)
    pos = sum(sum(y * k for y, k in zip(d["y"], d["mask"])) for d in docs)
    print(f"文档 {len(docs)} 篇 / 碎片 {sum(d['n_frag'] for d in docs)} / "
          f"相邻对 {n_pair}（参与评价 {n_eval}，正 {pos}）")
    print(f"每篇碎片 median {st.median([d['n_frag'] for d in docs])} "
          f"p90 {sorted(d['n_frag'] for d in docs)[int(len(docs)*0.9)]} "
          f"max {max(d['n_frag'] for d in docs)}")
    print(f"含横向表的文档 {sum(1 for d in docs if d['n_hsplit_tab'])} 篇；跳过 {skipped}")
    print(f"-> {args.out}  {Path(args.out).stat().st_size/1e6:.1f} MB")


if __name__ == "__main__":
    main()
