# -*- coding: utf-8 -*-
"""v6 渲染器：把 manifest 里的每张源表渲成 8 个条件的 PDF。

布局：A4，每页 34 行数据，一篇 136 行。
  base / P1 / P2 / P3 / P6 / P7 : 4 页
  P5 (表头孤立)                      : 5 页（页1 只有表头，数据从页2起）
行数恒为 136，这样 8 个条件才能配对比较。

用法：
  python utils/render_v6.py --limit 1        # 试跑一张表
  python utils/render_v6.py --split train    # 只渲 train
  python utils/render_v6.py                  # 全量
"""
import argparse
import asyncio
import json
import re
import sqlite3
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "dataset_v6"
MANIFEST = OUT / "manifest.json"

PAD, MARGIN_LR = 14, 15
ROWS_PER_PAGE = 34
N_PAGES = 4

CSS = """
* { box-sizing: border-box; }
body { margin:0; font-family:"DejaVu Sans",Arial,sans-serif; color:#111; }
.page { position:relative; }
.page + .page { page-break-before:always; break-before:page; }
.hdr { font-size:8pt; color:#555; border-bottom:0.5pt solid #999;
       padding-bottom:2pt; margin-bottom:5pt; text-align:center; }
.ftr { margin-top:4pt; padding-top:2pt;
       border-top:0.5pt solid #999; font-size:8pt; color:#555; text-align:center; }
.cap { font-weight:bold; margin:4pt 0 3pt; }
.note { color:#333; margin:5pt 0; }
table { width:100%; border-collapse:collapse; margin:0; table-layout:fixed; }
th { background:#eee; font-weight:bold; }
td, th { border:0.5pt solid #444; padding:1.2pt 2pt; text-align:left;
         vertical-align:top; line-height:1.15; }
td > div { width:100%; overflow:hidden; }
th > div { width:100%; overflow-wrap:break-word; }
.clip { overflow:hidden; }
.tot td { padding:0.5pt 2pt; }
"""


def esc(v):
    if v is None:
        return ""
    s = str(v)
    return (s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;"))


RUN_BREAK = re.compile(r"(?<=-)")      # a line may break right after a hyphen


def vlen(s):
    """Display width in character cells: CJK counts double."""
    return sum(2 if ord(ch) > 0x2E80 else 1 for ch in s)


def runs(v):
    """Unbreakable runs. Chromium only breaks at whitespace and after '-'."""
    return [p for tok in str(v).split() for p in RUN_BREAK.split(tok) if p] or [""]


def col_needs(cols, rows, fs):
    """Absolute width each column needs (mm) so no value is ever clipped.

    Two corrections learned the hard way:
      * splitting on whitespace only treats a 36-char uuid as one run, which
        inflates its demand to ~75mm and forces a global 0.74 downscale;
        every tight column then loses text to overflow:hidden.
      * the hyphen at a line end is itself cut away, so '2093-3' would render
        as '2093' + '3' and gold stops matching the page text -- add one
        character of slack for hyphenated values.
    """
    em = fs * 0.3528                      # 1pt = 0.3528mm
    need = []
    for j, c in enumerate(cols):
        n = max(vlen(p) for p in runs(c))
        hy = "-" in str(c)
        for r in rows:
            v = r[j]
            if v is None:
                continue
            n = max(n, max(vlen(p) for p in runs(v)))
            hy = hy or "-" in str(v)
        need.append(((n + (1 if hy else 0)) * em * 0.75) + 3.2)
    return need


FONT_LADDER = (8.0, 7.5, 7.0)          # report body sizes, largest first
PORTRAIT_W, LANDSCAPE_W = 210.0, 297.0


def need_sum(cols, rows, fs):
    return sum(col_needs(cols, rows, fs))


def layout_for(n_cols, cols, rows):
    """(orient, font_pt). Portrait first, landscape when portrait cannot fit.

    Decided per source table and shared by all 8 conditions, so the pairing
    still holds; it only asks "would a report print this on A4 or turn the
    page sideways".
    """
    for orient, pw in (("p", PORTRAIT_W), ("l", LANDSCAPE_W)):
        if orient == "p" and n_cols >= 9:
            continue
        av = pw - 2 * MARGIN_LR
        for fs in FONT_LADDER:
            if need_sum(cols, rows, fs) <= av:
                return orient, fs
    return "l", FONT_LADDER[-1]


def page_geom(doc):
    """Landscape for wide tables -- that is how real annual reports do it."""
    if doc.get("orient") == "l" or (doc.get("orient") is None and doc["n_cols"] >= 9):
        return LANDSCAPE_W, PORTRAIT_W
    return PORTRAIT_W, 297.0


def avail_width(doc):
    pw, _ = page_geom(doc)
    return pw - 2 * MARGIN_LR


def pick_font(doc, cols, rows):
    """The font is fixed per table in the manifest, never per condition."""
    fs = doc.get("font_pt")
    if fs:
        return float(fs)
    return layout_for(doc["n_cols"], cols, rows)[1]


def col_widths(cols, rows, fs, avail_mm=180.0):
    """Percent widths: satisfy each column's need first, spread the rest."""
    need = col_needs(cols, rows, fs)
    tot = sum(need)
    if tot <= avail_mm:
        extra = avail_mm - tot
        w = [x + extra * x / tot for x in need]
    else:
        # must never happen for a manifest-filtered table: it means some cell
        # will be cut. Shout, so the filter gets fixed instead of the symptom.
        print("  !! width over budget by %.1fmm (%d cols, %.1fpt)"
              % (tot - avail_mm, len(cols), fs), flush=True)
        w = [x * avail_mm / tot for x in need]
    return [x / avail_mm * 100.0 for x in w]


def group_html(widths):
    return "".join('<col style="width:%.2f%%">' % w for w in widths)


def tr_html(cells, cls=""):
    body = "".join("<td><div>%s</div></td>" % esc(c) for c in cells)
    return '<tr class="%s">%s</tr>' % (cls, body) if cls else "<tr>%s</tr>" % body


def th_html(cols):
    return "<tr>" + "".join("<th><div>%s</div></th>" % esc(c) for c in cols) + "</tr>"


def table_html(cols, rows, widths, head=True, extra="", style=""):
    inner = ("<thead>%s</thead>" % th_html(cols) if head else "")
    inner += "".join(tr_html(r) for r in rows) + extra
    return ('<table style="%s"><colgroup>%s</colgroup>%s</table>'
            % (style, group_html(widths), inner))


def rows_slice(rows, lo, hi):
    return rows[max(0, lo):max(0, hi)]


def build_pages(doc, rows, cond, fs=None, natural=False):
    """Return list of page HTML strings.

    rows_per_page comes from calibration (table-level), so every condition of
    the same source table uses the same pagination -> pairing stays intact.
    natural=True drops the clipping box so calibration can see real overflow
    (with overflow:hidden the PDF is always one page no matter how tall).
    """
    rpp = int(doc.get("rows_per_page", ROWS_PER_PAGE))
    rows = rows[:rpp * 4]
    cols = doc["cols"]
    avail = avail_width(doc)
    fs = pick_font(doc, cols, rows)
    w0 = col_widths(cols, rows, fs, avail)
    n = len(rows)
    cap = '<div class="cap">Table 1: %s</div>' % esc(doc["title"] or doc["table"])
    hdr = '<div class="hdr">%s &mdash; DATA REPORT</div>' % esc(doc["db"].upper())
    pages = []
    _, ph = page_geom(doc)
    body_h = ph - 2 * PAD

    def page(inner, no, total):
        # The footer is part of the flow in BOTH modes: calibration used to
        # drop it, but a static footer occupies ~14pt of flow height, so the
        # natural (calibration) shell measured a shorter page than the one
        # that ships -- rpp came out too high and pages silently overflowed.
        ftr = '<div class="ftr">Page %d of %d</div>' % (no, total)
        if natural:
            return ('<div class="page" style="font-size:%.1fpt">%s%s%s</div>'
                    % (fs, hdr, inner, ftr))
        return ('<div class="page" style="min-height:%.0fmm;font-size:%.1fpt">%s%s%s</div>'
                % (body_h, fs, hdr, inner, ftr))

    if cond == "P5_header_orphan":
        total = 5
        # page 1: caption + note + header pinned to the bottom, no data
        p1 = (cap + '<div class="note">All amounts are in local currency units. '
                    'Figures are unaudited unless stated otherwise.</div>'
              + table_html(cols, [], w0,
                           style="position:absolute;bottom:6mm;left:0;right:0;margin:0"))
        pages.append(page(p1, 1, total))
        for i in range(4):
            sl = rows_slice(rows, i * rpp, (i + 1) * rpp)
            pages.append(page(table_html(cols, sl, w0), i + 2, total))
        return pages

    total = 4
    if cond == "base":
        for i in range(total):
            sl = rows_slice(rows, i * rpp, (i + 1) * rpp)
            inner = (cap if i == 0 else "") + table_html(cols, sl, w0)
            pages.append(page(inner, i + 1, total))

    elif cond == "P1_drop_header":
        for i in range(total):
            sl = rows_slice(rows, i * rpp, (i + 1) * rpp)
            inner = (cap if i == 0 else "") + table_html(cols, sl, w0, head=(i == 0))
            pages.append(page(inner, i + 1, total))

    elif cond == "P2_drop_key":
        # page 1 keeps the key column; continuation pages drop it entirely
        cols2 = cols[1:]
        sub = [r[1:] for r in rows]
        w2 = col_widths(cols2, sub, fs, avail)
        for i in range(total):
            if i == 0:
                inner = cap + table_html(cols, rows_slice(rows, 0, rpp), w0)
            else:
                inner = table_html(cols2, rows_slice(sub, i * rpp, (i + 1) * rpp), w2)
            pages.append(page(inner, i + 1, total))

    elif cond == "P3_row_split":
        # row height follows the real layout, so the cut lands mid-row
        row_h = max(4.0, (body_h - 14.0) / max(1, rpp))
        half = row_h / 2.0
        for i in range(total):
            lo = i * rpp
            if i == 0:
                body = rows_slice(rows, 0, rpp - 1)
                inner = (cap + table_html(cols, body, w0)
                         + '<div class="clip" style="height:%.1fmm">%s</div>'
                         % (half, table_html(cols, [rows[rpp - 1]], w0,
                                             head=False, style="margin:0")))
            elif i < total - 1:
                tail = rows[lo - 1]
                body = rows_slice(rows, lo, lo + rpp - 1)
                inner = ('<div class="clip" style="height:%.1fmm">'
                         '<div style="margin-top:-%.1fmm">%s</div></div>'
                         % (half, half, table_html(cols, [tail], w0,
                                                   head=False, style="margin:0"))
                         + table_html(cols, body, w0)
                         + '<div class="clip" style="height:%.1fmm">%s</div>'
                         % (half, table_html(cols, [rows[lo + rpp - 1]], w0,
                                             head=False, style="margin:0")))
            else:
                tail = rows[lo - 1]
                body = rows_slice(rows, lo, n)
                inner = ('<div class="clip" style="height:%.1fmm">'
                         '<div style="margin-top:-%.1fmm">%s</div></div>'
                         % (half, half, table_html(cols, [tail], w0,
                                                   head=False, style="margin:0"))
                         + table_html(cols, body, w0))
            pages.append(page(inner, i + 1, total))

    elif cond == "P6_col_drift":
        # Widths re-estimated page by page -- what a renderer without a global
        # column model does. Each page still holds its own widest value, so no
        # cell is clipped: P6 moves the column boundaries, nothing else.
        # Slack is skewed left/right alternately so the drift stays visible.
        # If a page's own demand already exceeds the text column, drifting is
        # impossible without clipping -> fall back to the shared widths.
        k = len(cols)
        for i in range(total):
            sl = rows_slice(rows, i * rpp, (i + 1) * rpp)
            need = col_needs(cols, sl, fs)
            if sum(need) > avail:
                w = w0
            else:
                slack = avail - sum(need)
                skew = [1.0 + 0.8 * j / max(1, k - 1) if i % 2 else
                        1.8 - 0.8 * j / max(1, k - 1) for j in range(k)]
                ss = sum(skew)
                w = [(nd + slack * sk / ss) / avail * 100.0
                     for nd, sk in zip(need, skew)]
            inner = (cap if i == 0 else "") + table_html(cols, sl, w)
            pages.append(page(inner, i + 1, total))

    elif cond == "P7_page_total":
        for i in range(total):
            sl = rows_slice(rows, i * rpp, (i + 1) * rpp)
            tot = '<tr class="tot"><td colspan="%d"><b>Page Total</b></td><td colspan="%d"><b>%s</b></td></tr>' % (
                max(1, len(cols) // 2), max(1, len(cols) - len(cols) // 2),
                "{:,.2f}".format(1000.0 * (i + 1) + 235.67))
            inner = (cap if i == 0 else "") + table_html(cols, sl, w0, extra=tot)
            pages.append(page(inner, i + 1, total))

    else:
        raise ValueError("unknown cond " + cond)

    return pages


def html_doc(pages):
    # DOCTYPE is not optional: without it Chromium drops into quirks mode and
    # font-size stops being inherited into <table>, so every table silently
    # renders at the 12pt browser default instead of the calibrated size.
    # table/td/th get an explicit inherit as a second line of defence.
    return ("<!DOCTYPE html><html><head><meta charset='utf-8'><style>" + CSS
            + "table, td, th { font-size: inherit; }\n"
            + "</style></head><body>" + "".join(pages) + "</body></html>")


def font_size_for(n_cols):
    if n_cols <= 6:
        return 9.0
    if n_cols <= 8:
        return 8.5
    return 8.0


def load_rows(doc):
    con = sqlite3.connect("file:%s?mode=ro" % doc["db_path"], uri=True)
    try:
        q = 'SELECT %s FROM "%s" LIMIT ? OFFSET ?' % (
            ", ".join('"%s"' % c.replace('"', '""') for c in doc["cols"]),
            doc["table"].replace('"', '""'))
        rows = con.execute(q, (doc["window"]["n"], doc["window"]["start"])).fetchall()
    finally:
        con.close()
    return [list(r) for r in rows]


async def render_doc(browser, doc, base_dir):
    from playwright.async_api import Error as PWError
    rows = load_rows(doc)
    if len(rows) != doc["window"]["n"]:
        return doc["doc_id"], "rows %d != %d" % (len(rows), doc["window"]["n"]), []

    d = base_dir / doc["doc_id"]
    d.mkdir(parents=True, exist_ok=True)
    bad = []
    for cond in doc["conds"]:
        hp = d / (cond + ".html")
        pp = d / (cond + ".pdf")
        hp.write_text(html_doc(build_pages(doc, rows, cond)), encoding="utf-8")
        pw, ph = page_geom(doc)
        page = await browser.new_page(viewport={"width": int(pw / 25.4 * 96),
                                                "height": int(ph / 25.4 * 96)})
        try:
            await page.goto(hp.as_uri(), wait_until="load")
            await page.pdf(path=str(pp), width="%dmm" % pw, height="%dmm" % ph,
                           margin={"top": "%dmm" % PAD, "bottom": "%dmm" % PAD,
                                   "left": "%dmm" % MARGIN_LR, "right": "%dmm" % MARGIN_LR},
                           print_background=True)
        except PWError as exc:
            bad.append("%s: %s" % (cond, exc))
        finally:
            await page.close()
        if pp.exists():
            import fitz
            with fitz.open(pp) as f:
                want = 5 if cond == "P5_header_orphan" else 4
                if f.page_count != want:
                    bad.append("%s: %d pages (want %d)" % (cond, f.page_count, want))
    return doc["doc_id"], ("ok" if not bad else "; ".join(bad)), bad


async def main_async(args):
    manifest = json.load(open(MANIFEST))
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
    base_dir = OUT / "docs"
    base_dir.mkdir(parents=True, exist_ok=True)

    from playwright.async_api import async_playwright
    ok = bad = 0
    problems = []
    async with async_playwright() as p:
        b = await p.chromium.launch(args=["--no-sandbox", "--disable-dev-shm-usage"])
        for i, doc in enumerate(docs, 1):
            base = base_dir / doc["split"]
            base.mkdir(parents=True, exist_ok=True)
            did, status, errs = await render_doc(b, doc, base)
            if status == "ok":
                ok += 1
            else:
                bad += 1
                problems.append((did, status))
            if i % 10 == 0 or i == len(docs):
                print("  [%d/%d] ok=%d bad=%d" % (i, len(docs), ok, bad), flush=True)
        await b.close()

    ncond = len(docs[0]["conds"]) if docs else 0
    print("\nrendered tables: ok %d, bad %d (docs %d)"
          % (ok, bad, (ok + bad) * ncond))
    if problems:
        print("problems:")
        for did, msg in problems[:20]:
            print("  %-42s %s" % (did, msg[:120]))
        json.dump(problems, open(OUT / "render_problems.json", "w"), ensure_ascii=False, indent=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--split", default="")
    ap.add_argument("--ids", default="")
    args = ap.parse_args()
    asyncio.run(main_async(args))


if __name__ == "__main__":
    main()
