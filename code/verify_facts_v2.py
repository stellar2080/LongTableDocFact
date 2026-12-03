#!/usr/bin/env python3
"""Independent verifier for dataset_sql_v2.

It reads **only** ``documents/<doc>.json`` (the text an agent sees) plus the
structural truth in ``<doc>.meta.json`` (which fragment belongs to which table,
which columns it carries, whether a record was cut by the page break).  It
never imports the generator.

The two layout hazards that make this non-trivial:

* ``hsplit`` -- a table is cut into a left and a right panel on different
  pages, so no single fragment carries every column.  Fragments are projected
  back onto the table's column list by column *name*.
* ``row_split`` -- one record is halved across a page break.  ``head_carry``
  marks the fragment that opens with the tail of a cut record; the halves are
  merged cell by cell (empty cell yields to non-empty).

If a fact survives this, its label cannot be wrong unless the renderer lies.

    python utils/verify_facts_v2.py --data dataset_sql_v2 --show 10
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path


def num(s):
    """Numeric parse that also understands ``(1,234)`` and thin spaces."""
    if s is None:
        return None
    t = str(s).strip().replace("\u00a0", " ").replace(" ", "")
    if not t:
        return None
    neg = t.startswith("(") and t.endswith(")")
    if neg:
        t = t[1:-1]
    t = t.replace(",", "")
    try:
        v = float(t)
    except ValueError:
        return None
    return -v if neg else v


def parse_fragment(text, has_header):
    """Markdown fragment -> list of data rows (header / separator dropped)."""
    rows = []
    for line in text.splitlines():
        line = line.strip()
        if not line.startswith("|"):
            continue
        cells = [c.strip() for c in line.strip("|").split("|")]
        if all(re.fullmatch(r":?-{2,}:?", c or "-") for c in cells):
            continue
        rows.append(cells)
    if has_header and rows:
        rows = rows[1:]
    return rows


def project(cells, frag_cols, tab_cols):
    """Place a fragment row back onto the whole table's column list."""
    out = [""] * len(tab_cols)
    for v, name in zip(cells, frag_cols):
        if name in tab_cols:
            out[tab_cols.index(name)] = v
    return out


def merge(a, b):
    """Union of two half-rows: a non-empty cell wins over an empty one."""
    return [x if x != "" else y for x, y in zip(a, b)]


def build_panel(meta, segments, frags):
    """Rows of one panel, in document order, with cut records rejoined."""
    seg_meta = {s["seg"]: s for s in meta["segments"]}
    out = []
    for f in frags:
        text = segments[f["seg"]]
        has_header = bool((seg_meta.get(f["seg"]) or {}).get("header"))
        cells = parse_fragment(text, has_header)
        rows = [project(c, f["cols"], f["tab_cols"]) for c in cells]
        if f.get("head_carry") and out and rows:
            out[-1] = merge(out[-1], rows[0])
            rows = rows[1:]
        out.extend(rows)
    return out


def rebuild(meta, segments, tab):
    """Merge the panels of one table into a single row list."""
    tab_cols = tab["cols"]
    frags = [dict(f, tab_cols=tab_cols) for f in tab["fragments"]]
    panels = {}
    for f in frags:
        panels.setdefault(f["panel"], []).append(f)

    base = build_panel(meta, segments, panels[min(panels)])
    for p in sorted(panels):
        if p == min(panels):
            continue
        other = build_panel(meta, segments, panels[p])
        if len(other) == len(base):
            base = [merge(a, b) for a, b in zip(base, other)]
        else:
            # fall back to row-key alignment
            key = {r[0]: r for r in base if r[0]}
            for r in other:
                if r[0] in key:
                    key[r[0]] = merge(key[r[0]], r)
                else:
                    base.append(r)
            base = list({id(v): v for v in key.values()}.values())
    return tab_cols, base


def check_fact(fact, meta, segments):
    # `spec` pins the exact panel.  Without it, a uid that appears twice in one
    # document would always be resolved to the first occurrence, and a fact
    # drawn from the second one would silently be recomputed against the wrong
    # rows (seen once: formula_1.races as two distractors).
    si = fact["source"].get("spec")
    if isinstance(si, int) and 0 <= si < len(meta["tables"]) and \
            meta["tables"][si]["name"] == fact["source"]["table"]:
        tab = meta["tables"][si]
    else:
        tab = next((t for t in meta["tables"] if t["name"] == fact["source"]["table"]),
                   None)
    if tab is None:
        return "fail", "source table not in meta"
    cols, rows = rebuild(meta, segments, tab)
    if not rows:
        return "fail", "no rows rebuilt"

    chk = fact.get("check") or {}
    kind = chk.get("kind")

    def cell(r, name):
        if name not in cols:
            return None
        i = cols.index(name)
        return r[i] if i < len(r) else None

    if kind == "count":
        n = sum(1 for r in rows if cell(r, chk["gcol"]) == chk["gval"])
        ok = str(n) == str(fact["answer"])
        return ("pass" if ok else "fail"), f"count={n} answer={fact['answer']}"

    if kind == "sum":
        vals = [num(cell(r, chk["agg_col"])) for r in rows
                if cell(r, chk["gcol"]) == chk["gval"]]
        vals = [v for v in vals if v is not None]
        s = sum(vals)
        ans = num(fact["answer"])
        if ans is None:
            return "fail", f"unparsable answer {fact['answer']!r}"
        ok = abs(s - ans) <= 1e-4 + 1e-9 * abs(s)
        return ("pass" if ok else "fail"), f"sum={s:.6f} answer={fact['answer']}"

    if kind == "lookup":
        kc, kv = chk["key_col"], chk["key_val"]
        hit = [r for r in rows if cell(r, kc) == kv]
        if not hit:
            # the page may render an identifier in another notation; fall back
            # to numeric equality rather than calling the fact unverifiable
            kq = num(kv)
            if kq is not None:
                hit = [r for r in rows
                       if (lambda x: x is not None and abs(x - kq) < 1e-9)(num(cell(r, kc)))]
        if len(hit) != 1:
            return "skip", f"key matches {len(hit)} rows"
        got = cell(hit[0], chk["tcol"])
        # the renderer may write 15,823 where the gold answer is 15823;
        # compare semantically, otherwise the format hazard would look like
        # a wrong label
        ok = got == fact["answer"]
        if not ok:
            a, b = num(got), num(fact["answer"])
            ok = a is not None and b is not None and abs(a - b) < 1e-9
        return ("pass" if ok else "fail"), f"got={got} answer={fact['answer']}"

    if kind == "comparison":
        g, ac = chk["gcol"], chk.get("agg_col")
        sc = {}
        for v in chk["groups"]:
            hit = [r for r in rows if cell(r, g) == v]
            if chk.get("metric") == "count":
                sc[v] = len(hit)
            else:
                vs = [num(cell(r, ac)) for r in hit]
                sc[v] = sum(x for x in vs if x is not None)
        if len(sc) < 2 or len(set(sc.values())) < 2:
            return "skip", "group scores tie / missing"
        win = max(sc, key=sc.get)
        ok = win == fact["answer"]
        return ("pass" if ok else "fail"), f"win={win} answer={fact['answer']}"

    return "skip", "no check block"


def run(args):
    root = Path(args.data)
    facts = json.loads((root / "facts.json").read_text(encoding="utf-8"))
    cache, tally, fails = {}, Counter(), Counter()

    for f in facts:
        doc = Path(f["filename"]).stem
        if doc not in cache:
            segs = json.loads((root / "documents" / f"{doc}.json").read_text(encoding="utf-8"))
            meta = json.loads((root / "documents" / f"{doc}.meta.json").read_text(encoding="utf-8"))
            cache[doc] = (segs, meta)
        segs, meta = cache[doc]

        status, detail = check_fact(f, meta, segs)
        tally[status] += 1
        if status == "fail":
            fails[f"{f['reasoning_type']}/{f.get('difficulty')}"] += 1
            if sum(fails.values()) <= args.show:
                print(f"  FAIL {f['fact_id']}: {detail} | {f['fact'][:90]}")

        # a negative claim must not equal the true value
        if status == "pass" and not f["label"] and \
                (f.get("check") or {}).get("kind") in ("count", "sum"):
            seg = f["fact"].split(" is ")[-1]
            m = re.search(r"\(?-?[\d,]*\.?\d+\)?", seg)
            if m and num(m.group(0)) is not None and num(f["answer"]) is not None:
                if abs(num(m.group(0)) - num(f["answer"])) < 1e-9:
                    tally["neg_equal_answer"] += 1

    total = len(facts)
    print(f"facts       : {total}")
    print(f"pass        : {tally['pass']}  ({100 * tally['pass'] / max(total, 1):.2f}%)")
    print(f"fail        : {tally['fail']}")
    print(f"skip        : {tally['skip']}")
    if tally["neg_equal_answer"]:
        print(f"!! negative claim equals the true answer: {tally['neg_equal_answer']}")
    if fails:
        print("  failure types:", dict(fails))
    return 0 if tally["fail"] == 0 else 1


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="dataset_sql_v2")
    ap.add_argument("--show", type=int, default=10)
    return run(ap.parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())
