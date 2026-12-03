#!/usr/bin/env python3
"""render_v7.py — P1 x P2 x P5 的复合条件渲染。

在 v6 渲染器之上只做一件事：把三个现象拆成三个正交开关，
任意组合。单现象（base/P1/P2/P5）沿用 dataset_v6 的产物，本脚本只渲复合格。

  开关                    含义
  orphan_header=True      P5：第 1 页只有表题+表头，表头钉在页底，数据从第 2 页起
  head_on_cont=False      P1：续页不重印表头
  drop_key_on_cont=True   P2：续页不保留 index 0 的键列

复合条件命名与开关的对应见 CONDS。

用法：
  python utils/render_v7.py --split test --limit 1
  python utils/render_v7.py --ids bird_xxx --conds C12_p1p2,C125_p1p2p5
"""
import argparse
import asyncio
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from render_v6 import (PAD, MARGIN_LR, page_geom, avail_width, pick_font,
                       col_widths, table_html, rows_slice, html_doc,
                       load_rows, esc)

ROOT = Path(__file__).resolve().parent.parent
SRC_MANIFEST = ROOT / "dataset_v6" / "manifest.json"
OUT = ROOT / "dataset_v7"
LOG = OUT / "render_log.jsonl"

# name -> (orphan_header, head_on_cont, drop_key_on_cont)
CONDS = {
    "C12_p1p2":    (False, False, True),
    "C15_p1p5":    (True,  False, False),
    "C25_p2p5":    (True,  True,  True),
    "C125_p1p2p5": (True,  False, True),
}
WANT_PAGES = {k: (5 if v[0] else 4) for k, v in CONDS.items()}


def build_pages(doc, rows, spec, natural=False):
    """Return list of page HTML strings for a composite condition."""
    orphan, head_cont, drop = spec
    rpp = int(doc.get("rows_per_page", 34))
    rows = rows[:rpp * 4]
    cols = doc["cols"]
    avail = avail_width(doc)
    fs = pick_font(doc, cols, rows)
    w0 = col_widths(cols, rows, fs, avail)

    # P2: continuation pages carry neither the key column nor its header
    cols_c = cols[1:] if drop else cols
    rows_c = [r[1:] for r in rows] if drop else rows
    w_c = col_widths(cols_c, rows_c, fs, avail) if drop else w0

    cap = '<div class="cap">Table 1: %s</div>' % esc(doc["title"] or doc["table"])
    hdr = '<div class="hdr">%s &mdash; DATA REPORT</div>' % esc(doc["db"].upper())
    _, ph = page_geom(doc)
    body_h = ph - 2 * PAD
    total = 5 if orphan else 4
    pages = []

    def page(inner, no):
        ftr = '<div class="ftr">Page %d of %d</div>' % (no, total)
        if natural:
            return ('<div class="page" style="font-size:%.1fpt">%s%s%s</div>'
                    % (fs, hdr, inner, ftr))
        return ('<div class="page" style="min-height:%.0fmm;font-size:%.1fpt">%s%s%s</div>'
                % (body_h, fs, hdr, inner, ftr))

    def data_page(i, head, first=False):
        # P2 drops the key column on CONTINUATION pages only: page 1 always
        # keeps the full schema, otherwise the table never declares its key.
        if drop and not first:
            return table_html(cols_c, rows_slice(rows_c, i * rpp, (i + 1) * rpp),
                              w_c, head=head)
        return table_html(cols, rows_slice(rows, i * rpp, (i + 1) * rpp),
                          w0, head=head)

    if orphan:
        # page 1: caption + note + full header pinned to the page bottom, no data
        p1 = (cap + '<div class="note">All amounts are in local currency units. '
                    'Figures are unaudited unless stated otherwise.</div>'
              + table_html(cols, [], w0,
                           style="position:absolute;bottom:6mm;left:0;right:0;margin:0"))
        pages.append(page(p1, 1))
        for i in range(4):
            pages.append(page(data_page(i, head_cont), i + 2))
        return pages

    for i in range(4):
        inner = ((cap if i == 0 else "")
                 + data_page(i, True if i == 0 else head_cont, first=(i == 0)))
        pages.append(page(inner, i + 1))
    return pages


async def render_doc(browser, doc, base_dir, cond_names):
    from playwright.async_api import Error as PWError
    rows = load_rows(doc)
    if len(rows) != doc["window"]["n"]:
        return doc["doc_id"], "rows %d != %d" % (len(rows), doc["window"]["n"]), []

    d = base_dir / doc["doc_id"]
    d.mkdir(parents=True, exist_ok=True)
    bad = []
    rec = {"doc_id": doc["doc_id"], "split": doc["split"], "conds": {}}
    for cond in cond_names:
        spec = CONDS[cond]
        hp = d / (cond + ".html")
        pp = d / (cond + ".pdf")
        html = html_doc(build_pages(doc, rows, spec))
        hp.write_text(html, encoding="utf-8")
        # structural self-check on the HTML before spending a browser page
        n_thead = html.count("<thead")
        pw, ph = page_geom(doc)
        page = await browser.new_page(viewport={"width": int(pw / 25.4 * 96),
                                                "height": int(ph / 25.4 * 96)})
        try:
            await page.goto(hp.as_uri(), wait_until="load")
            await page.pdf(path=str(pp), width="%dmm" % pw, height="%dmm" % ph,
                           margin={"top": "%dmm" % PAD, "bottom": "%dmm" % PAD,
                                   "left": "%dmm" % MARGIN_LR,
                                   "right": "%dmm" % MARGIN_LR},
                           print_background=True)
        except PWError as exc:
            bad.append("%s: %s" % (cond, exc))
        finally:
            await page.close()
        if pp.exists():
            import pymupdf
            with pymupdf.open(pp) as f:
                want = WANT_PAGES[cond]
                if f.page_count != want:
                    bad.append("%s: %d pages (want %d)" % (cond, f.page_count, want))
                per_page_cols = []
                for pg in f:
                    words = pg.get_text("words")
                    xs = sorted({round(w[0] / 6) for w in words})
                    per_page_cols.append(len(xs))
                rec["conds"][cond] = {
                    "pages": f.page_count,
                    "thead": n_thead,
                    "drop": spec[2],
                    "orphan": spec[0],
                    "head_cont": spec[1],
                    "n_cols": len(doc["cols"]),
                }
    rec["status"] = "ok" if not bad else "; ".join(bad)
    return doc["doc_id"], rec["status"], [rec]


async def main_async(args):
    manifest = json.load(open(SRC_MANIFEST))
    docs = manifest["docs"]
    if args.split:
        docs = [d for d in docs if d["split"] == args.split]
    if args.ids:
        want = set(args.ids.split(","))
        docs = [d for d in docs if d["doc_id"] in want]
    if args.limit:
        docs = docs[:args.limit]
    if not docs:
        print("no docs selected")
        return

    conds = args.conds.split(",") if args.conds else list(CONDS)
    unknown = [c for c in conds if c not in CONDS]
    if unknown:
        raise SystemExit("unknown conds: %s" % unknown)

    base_dir = OUT / "docs"
    base_dir.mkdir(parents=True, exist_ok=True)
    LOG.parent.mkdir(parents=True, exist_ok=True)

    from playwright.async_api import async_playwright
    ok = bad = 0
    problems = []
    logf = open(LOG, "a", encoding="utf-8")
    async with async_playwright() as p:
        b = await p.chromium.launch(args=["--no-sandbox", "--disable-dev-shm-usage"])
        for i, doc in enumerate(docs, 1):
            base = base_dir / doc["split"]
            base.mkdir(parents=True, exist_ok=True)
            did, status, recs = await render_doc(b, doc, base, conds)
            for r in recs:
                logf.write(json.dumps(r, ensure_ascii=False) + "\n")
            if status == "ok":
                ok += 1
            else:
                bad += 1
                problems.append((did, status))
            if i % 10 == 0 or i == len(docs):
                print("  [%d/%d] ok=%d bad=%d" % (i, len(docs), ok, bad), flush=True)
        await b.close()
    logf.close()

    print("\nrendered docs: ok %d, bad %d (pdfs %d)"
          % (ok, bad, (ok + bad) * len(conds)))
    if problems:
        print("problems:")
        for did, msg in problems[:20]:
            print("  %-42s %s" % (did, msg[:140]))
        json.dump(problems, open(OUT / "render_problems.json", "w"),
                  ensure_ascii=False, indent=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--split", default="")
    ap.add_argument("--ids", default="")
    ap.add_argument("--conds", default="")
    args = ap.parse_args()
    asyncio.run(main_async(args))


if __name__ == "__main__":
    main()
