"""把 dataset_sql_v2 的文本片段 + meta 还原成可读 PDF。

设计原则
--------
1. **一个「视觉页」= 一个物理页**，页内片段按 meta 的 ``seg`` 顺序纵向排列。
2. 五类版式机制逐一落实（这是本脚本的主要目的，实验仍用文本）：

   ============ ==========================================================
   hsplit       同一张表被水平切列后**串行续排**：前若干页只有左半部分列、
                后若干页只有右半部分列，两侧各自重复表头。这正是宽表横向
                溢出后的真实形态（不是左右并排折页）。
   row_split    ``tail_cut`` 片段末行只余部分列、``head_carry`` 片段表头后
                首行只余其余列 —— 原样渲染，页尾/页首各留残缺行，不补全。
   sibling      独立 spec 的表，caption 自带 ``(previous period)`` 等标识。
   numfmt       文本里已是千分位/小数位形态，原样渲染，不再二次格式化。
   page_noise   7 类固定短语 + 页码；按语义分派到页眉 / 页脚 / 正文。
   ============ ==========================================================

3. 文字一律不改写（含 OCR 噪声、``≠`` / ``°`` 等原始字符），只做
   markdown 管道表 -> HTML table 的结构转换。
4. 版式沿用 v1 ``render_pdf.py`` 的视觉语言（细黑边、灰底表头、Arial），
   避免两版数据集看起来出自两套系统。

页数说明
--------
每个表片段一页，片段总数 = ``meta["n_pages"]``（实测 23,880 = 23,880），
所以 PDF 页数与 ``meta["n_pages"]`` 严格相等。个别页若内容高于 A4 可用高度，
测量后会按比例缩字号（最小 0.55）压回一页，不截断文字。

横向溢出
--------
``table-layout: auto`` 下，列宽下限是该列**最长不可断片段**的宽度；表里只要有
URL / 长哈希 / 无空格长串，各列下限之和就可能超过版心，表格顶出页面右边被裁掉
（实测 4 篇 / 11 页，最多超出 150pt）。

修复只对**确实越界的表**改 ``table-layout: fixed`` + 百分比 colgroup，列宽按
``sqrt(max-content)`` 加权（最小化 Σ(Cᵢ/wᵢ) 的最优解），其余表仍走 auto。
仅把 ``overflow-wrap`` 改成 ``anywhere`` 不行：那会把各列下限一起打掉，正文
被挤成一字一行。

判据不能用屏幕测量：Chromium 只在打印时启用 ``hyphens: auto``，屏幕量出的
表格宽度约为打印的 1.17 倍，按屏幕判会把 270 页误判成溢出。所以分两轮：
``check_pdf_margins.py`` 扫成品 PDF → ``--fix-json`` 只重渲越界页。

用法
----
    python utils/render_v2_pdf.py                      # 全量
    python utils/render_v2_pdf.py --limit 3 --workers 2 # 试渲染
    python utils/render_v2_pdf.py --docs test_d00002    # 指定文档
    python utils/render_v2_pdf.py --fix-json <json>      # 只重渲越界页并定宽
"""

from __future__ import annotations

import argparse
import asyncio
import html
import json
import re
import sys
import time
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent
DOC_DIR = BASE / "dataset_sql_v2" / "documents"
HTML_DIR = BASE / "dataset_sql_v2" / "documents_html"
PDF_DIR = BASE / "dataset_sql_v2" / "documents_pdf"

PAGE_W_MM = 210
PAGE_H_MM = 297
MARGIN_MM = 14
# 一页内容区高度：页高 - 上下边距 - 少量余量（避免 1px 溢出就翻页）
CONTENT_H_MM = PAGE_H_MM - 2 * MARGIN_MM - 12

HEADER_HINTS = ("annual report", "confidential", "data as of")
FOOTER_HINTS = ("continued on next page", "see the appendix", "notes:", "source:")
PAGENUM_RE = re.compile(r"^[—–-]\s*\d+\s*[—–-]$")
PANEL_FONT = 0.85   # 双栏并排时的字号系数（半栏宽下相当于全宽小一号）


# --------------------------------------------------------------------------- 文本
def classify_noise(text: str) -> str:
    s = text.strip().lower()
    if PAGENUM_RE.match(s):
        return "pagenum"
    if any(h in s for h in HEADER_HINTS):
        return "header"
    if any(h in s for h in FOOTER_HINTS):
        return "footer"
    return "body"


def split_md_row(line: str) -> list[str]:
    s = line.strip()
    if s.startswith("|"):
        s = s[1:]
    if s.endswith("|"):
        s = s[:-1]
    return [c.strip() for c in s.split("|")]


def is_sep_row(cells: list[str]) -> bool:
    return bool(cells) and all(
        c == "" or re.fullmatch(r":?-{2,}:?", c.replace(" ", "")) for c in cells
    )


def parse_md_table(text: str, n_head: int = 1) -> tuple[list[list[str]] | None, list[list[str]]]:
    """Split the markdown of one fragment into (header rows, body rows).

    ``n_head`` is the number of header rows: 0 for a continuation fragment, 1
    for a plain table, 2-3 when the header itself is a tree.  Older callers
    passed a bool; ``True``/``False`` still work because they are 1/0.
    """
    n_head = int(n_head or 0)
    rows = [split_md_row(ln) for ln in text.split("\n") if ln.strip()]
    rows = [r for r in rows if not is_sep_row(r)]
    if not rows:
        return None, []
    width = max(len(r) for r in rows)
    rows = [r + [""] * (width - len(r)) for r in rows]
    if n_head <= 0:
        return None, rows
    return rows[:n_head], rows[n_head:]


def render_table(
    head: list[list[str]] | None,
    body: list[list[str]],
    cls: str,
    colw: list[float] | None = None,
    hdr: list[list[list]] | None = None,
) -> str:
    """One table.  ``hdr`` (if given) carries the real colspan/rowspan."""
    thead = ""
    if hdr:
        trs = []
        for lv in hdr:
            cells = "".join(
                '<th colspan="%d" rowspan="%d">%s</th>' % (int(cs), int(rs), html.escape(str(t)))
                for t, cs, rs in lv
            )
            trs.append("<tr>" + cells + "</tr>")
        thead = "<thead>" + "".join(trs) + "</thead>"
    elif head:
        thead = ("<thead><tr>"
                 + "".join(f"<th>{html.escape(c)}</th>" for c in head[0])
                 + "</tr></thead>")
    tb = "".join(
        "<tr>" + "".join(f"<td>{html.escape(c)}</td>" for c in r) + "</tr>" for r in body
    )
    if colw:
        cls = (cls + " fx").strip()
        cg = "<colgroup>" + "".join(f'<col style="width:{w:.3f}%">' for w in colw) + "</colgroup>"
    else:
        cg = ""
    return f'<table class="{cls}">{cg}{thead}<tbody>{tb}</tbody></table>'


def font_size_for(ncols: int) -> float:
    if ncols <= 3:
        return 11.0
    if ncols <= 5:
        return 10.0
    if ncols <= 8:
        return 9.0
    if ncols <= 11:
        return 8.0
    return 7.0


# --------------------------------------------------------------------------- 组装
CSS = f"""
@page {{
    size: {PAGE_W_MM}mm {PAGE_H_MM}mm;
    margin: {MARGIN_MM}mm 15mm;
}}
html, body {{
    margin: 0; padding: 0;
    font-family: Arial, Helvetica, "Microsoft YaHei", "Noto Sans CJK SC",
                 "DejaVu Sans", sans-serif;
    color: #111;
}}
/* 注意：不要用 flex 做页容器 —— Chromium 打印时会拆分 flex 容器，
   导致每个 section 被切成两页（屏幕测量却看不出）。用块级 + 绝对定位页脚。 */
.page {{
    page-break-after: always; break-after: page;
    page-break-inside: avoid; break-inside: avoid;
    position: relative;
    min-height: {CONTENT_H_MM}mm;
    padding-bottom: 9mm;
    box-sizing: border-box;
}}
.page:last-child {{ page-break-after: auto; break-after: auto; }}
.hdr {{
    font-size: 8.5pt; color: #555; letter-spacing: 0.6pt;
    border-bottom: 0.5pt solid #999;
    padding-bottom: 2pt; margin-bottom: 6pt; text-align: center;
}}
.ftr {{
    position: absolute; left: 0; right: 0; bottom: 0;
    padding-top: 3pt;
    border-top: 0.5pt solid #999;
    font-size: 8.5pt; color: #555; text-align: center;
}}
.body {{ }}
.cap {{ font-size: 10pt; font-weight: bold; margin: 6pt 0 3pt; }}
.note {{ font-size: 8.5pt; color: #444; margin: 4pt 0; }}
table {{ width: 100%; border-collapse: collapse; margin: 3pt 0 8pt; }}
th {{ background: #eeeeee; font-weight: bold; }}
td, th {{
    border: 0.6pt solid #444; padding: var(--pad, 1.8pt) 2.5pt;
    text-align: left; vertical-align: top;
    line-height: 1.2;
    overflow-wrap: break-word; word-break: normal; hyphens: auto;
}}
table.cont th {{ background: #f7f7f7; }}
/* 横向溢出兜底：只作用于量出「auto 布局顶出版心」的表，列宽由 colgroup 固定 */
table.fx {{ table-layout: fixed; }}
table.fx td, table.fx th {{ overflow-wrap: anywhere; }}
/* hsplit：左右两栏，列宽按各 panel 的列数比例分配 */
.split {{ display: grid; column-gap: 4mm; }}
.split > div {{ min-width: 0; }}
.split table {{ margin-top: 0; }}
.panel-tag {{ font-size: 7.5pt; color: #777; margin: 0 0 2pt; }}
/* two_up：两个**不同的表**左右并排，各自跨页续排（行高互不影响）。
   minmax(0,1fr) 是必须的：1fr 的自动最小值是 min-content，宽表会把栏撑开。 */
.panels {{
    display: grid;
    grid-template-columns: minmax(0, 1fr) minmax(0, 1fr);
    column-gap: 5mm;
    align-items: start;
}}
.panel {{ min-width: 0; }}
.panel table {{ margin-top: 0; }}
.panel .cap {{ margin-top: 0; }}
/* 双栏单元格用 break-word 而不是 anywhere：定宽布局下宽度已经锁死，
   不会再溢出，而 anywhere 会把 drysddo01 硬切成 drysddo / 01。 */
.panel table.fx td, .panel table.fx th {{ overflow-wrap: break-word; }}
"""


def _build_pages_two_up(segs: list[str], meta: dict) -> list[dict]:
    """two_up 变体的页序：一页 1~2 张不同的表，按 page_tables 左右排列。"""
    seg_info: dict[int, dict] = {}
    for s, txt in zip(meta["segments"], segs):
        d = dict(s)
        d["text"] = txt
        seg_info[int(s["seg"])] = d

    order = sorted(seg_info)
    pages: list[dict] = []
    for pg, specs in enumerate(meta["page_tables"]):
        items = [seg_info[i] for i in order if int(seg_info[i]["page"]) == pg]
        noise = [
            (classify_noise(x["text"]), x["text"].strip())
            for x in items
            if x["kind"] == "noise"
        ]
        panels = []
        for spec in specs:
            cap = next(
                (x["text"].strip() for x in items if x["kind"] == "caption" and int(x["spec"]) == spec),
                None,
            )
            tab = next(
                (x for x in items if x["kind"] == "table" and int(x["spec"]) == spec), None
            )
            if tab is not None:
                panels.append({"caption": cap, "table": tab})
        pages.append({"panels": panels, "noise": noise})
    return pages


def build_visual_pages(segs: list[str], meta: dict) -> list[dict]:
    """把片段排成「视觉页」：一段表 = 一页，严格按 meta 的 seg 顺序。

    hsplit 的 panel 0 / panel 1 片段在 meta 里本来就是串行的（先 0..11 页、
    再 12..23 页），这正是宽表「横向溢出后续排」的真实形态：前若干页只有
    左半部分列、后若干页只有右半部分列，两侧各自带表头。若强行左右并排，
    会与 meta 分页点不一致（两个 panel 独立按列数分页，起点不同），反而
    出现行错位与空白页。

    two_up 变体（meta 带 ``page_tables``）走另一条路：页序由生成器给定，
    一页可能有 1~2 张**不同的表**，按 ``page_tables[page]`` 的顺序左右排。
    """
    if meta.get("page_tables") is not None:
        return _build_pages_two_up(segs, meta)

    seg_info: dict[int, dict] = {}
    for s, txt in zip(meta["segments"], segs):
        d = dict(s)
        d["text"] = txt
        seg_info[int(s["seg"])] = d

    # 页级素材：caption / 各类 noise
    page_caption: dict[int, str] = {}
    page_noise: dict[int, list[tuple[str, str]]] = {}
    for s in seg_info.values():
        pg = int(s["page"])
        if s["kind"] == "caption":
            page_caption.setdefault(pg, s["text"].strip())
        elif s["kind"] == "noise":
            page_noise.setdefault(pg, []).append((classify_noise(s["text"]), s["text"].strip()))

    # 每张表的首个片段所在页才带 caption
    caption_pages: dict[int, str] = {}
    for t in meta.get("tables", []):
        frags = [f for f in t.get("fragments", []) if f.get("panel") in (None, 0)]
        if frags:
            first_pg = int(seg_info[min(f["seg"] for f in frags)]["page"])
            if first_pg in page_caption:
                caption_pages[first_pg] = page_caption[first_pg]

    pages: list[dict] = []
    for t in meta.get("tables", []):
        for f in sorted(t.get("fragments", []), key=lambda x: x["seg"]):
            info = seg_info[f["seg"]]
            pg = int(info["page"])
            pages.append(
                {
                    "caption": caption_pages.get(pg),
                    "table": info,
                    "noise": page_noise.get(pg, []),
                }
            )
    return pages


def _table_div(info: dict, shrink: float, colw: list[float] | None, panel: bool = False) -> str:
    n_head = int(info.get("header_rows") or (1 if info.get("header") else 0))
    head, rows = parse_md_table(info["text"], n_head)
    ncols = len(info.get("cols") or []) or (len(head[0]) if head else 4)
    cls = "t" if info.get("header") else "t cont"
    # 半栏宽只有全宽的一半，字号不降就等于全宽 20pt：断词更多、行更高。
    # 期刊里的并排表本来就比正文小一号，这里统一取 0.85。
    fs = max(5.0, font_size_for(ncols) * shrink * (PANEL_FONT if panel else 1.0))
    pad = max(0.8, 1.8 * shrink)
    return (
        f'<div style="font-size:{fs:.2f}pt;--pad:{pad:.2f}pt">'
        f"{render_table(head, rows, cls, colw, hdr=info.get('hdr'))}</div>"
    )


def render_page(page: dict, shrink: float = 1.0, colw=None) -> str:
    hdr, ftr, body, pagenum = [], [], [], None
    for where, txt in page["noise"]:
        if where == "pagenum":
            pagenum = txt
        elif where == "header":
            hdr.append(txt)
        elif where == "footer":
            ftr.append(txt)
        else:
            body.append(f'<p class="note">{html.escape(txt)}</p>')

    panels = page.get("panels")
    if panels:
        if len(panels) == 1:
            # 单栏页：与 v2 原路径完全一致，不加 wrapper，避免任何排版差异
            p0 = panels[0]
            if p0["caption"]:
                body.append(f'<p class="cap">{html.escape(p0["caption"])}</p>')
            cw = colw if isinstance(colw, list) else None
            body.append(_table_div(p0["table"], shrink, cw))
        else:
            cells = []
            for p0 in panels:
                inner = ""
                if p0["caption"]:
                    inner += f'<p class="cap">{html.escape(p0["caption"])}</p>'
                cw = colw.get(int(p0["table"]["seg"])) if isinstance(colw, dict) else None
                inner += _table_div(p0["table"], shrink, cw, panel=True)
                cells.append(
                    f'<div class="panel" data-seg="{int(p0["table"]["seg"])}">{inner}</div>'
                )
            body.append('<div class="panels">' + "".join(cells) + "</div>")
    else:
        if page["caption"]:
            body.append(f'<p class="cap">{html.escape(page["caption"])}</p>')
        body.append(_table_div(page["table"], shrink, colw if isinstance(colw, list) else None))

    head_html = f'<div class="hdr">{html.escape(" · ".join(hdr))}</div>' if hdr else ""
    foot_items = ftr + ([pagenum] if pagenum else [])
    foot_html = (
        f'<div class="ftr">{html.escape("  ".join(foot_items))}</div>' if foot_items else ""
    )
    return (
        f'<section class="page">{head_html}'
        f'<div class="body">{"".join(body)}</div>{foot_html}</section>'
    )


def build_html(
    doc_id: str,
    segs: list[str],
    meta: dict,
    shrink: dict[int, float] | None = None,
    colw: dict[int, list[float]] | None = None,
):
    pages = build_visual_pages(segs, meta)
    shrink = shrink or {}
    colw = colw or {}
    sections = "".join(
        render_page(p, shrink.get(i, 1.0), colw.get(i)) for i, p in enumerate(pages)
    )
    doc = (
        f'<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">'
        f"<title>{html.escape(doc_id)}</title><style>{CSS}</style></head>"
        f'<body>{sections}</body></html>'
    )
    return doc, len(pages)


# --------------------------------------------------------------------------- 适配
# 第一遍量出每页真实内容高度，超出可用高度的页按比例缩字号（不是 zoom，
# zoom 在打印时会行重叠），第二遍重排。保证「一页一屏」且页数 = n_pages。
AVAIL_PX = CONTENT_H_MM * 96.0 / 25.4

MEASURE_JS = f"""
() => {{
  const AVAIL = {AVAIL_PX};
  const H = (el) => {{
    if (!el) return 0;
    const cs = getComputedStyle(el);
    return el.getBoundingClientRect().height
         + parseFloat(cs.marginTop || 0) + parseFloat(cs.marginBottom || 0);
  }};
  // 各列 max-content 宽度 -> 百分比 colgroup。
  // 分配按 sqrt(max-content) 加权：表格总高度 ≈ Σ(该列文字总宽 / 列宽)，在列宽
  // 之和固定时最小化 Σ(C_i/w_i) 的最优解是 w_i ∝ sqrt(C_i)。直接用 max-content
  // 比例会把带长段落的列吃掉大半版面、把其余列压到 20px，行数反而暴涨。
  // 单列上限 40%（防止长 URL 独占版面），下限 22px（防止短列一字一行）。
  const planWidths = (cw, avail) => {{
    if (!cw.length) return null;
    const MINW = 22, CAP = avail * 0.40;
    const wt = cw.map(x => Math.sqrt(Math.max(x, 1)));
    let w = cw.map(() => Math.min(MINW, avail / cw.length));
    let rest = avail - w.reduce((a, b) => a + b, 0);
    let act = cw.map((_, i) => i);
    let guard = 0;
    while (rest > 0.5 && act.length && guard++ < 24) {{
      const ws = act.reduce((a, i) => a + wt[i], 0);
      const hit = [];
      for (const i of act) {{
        const room = CAP - w[i];
        if (rest * wt[i] / ws > room) hit.push([i, room]);
      }}
      if (!hit.length) {{
        for (const i of act) w[i] += rest * wt[i] / ws;
        rest = 0;
      }} else {{
        for (const [i, room] of hit) {{ w[i] += room; rest -= room; }}
        act = act.filter(i => !hit.some(h => h[0] === i));
      }}
    }}
    const tot = w.reduce((a, b) => a + b, 0);
    return w.map(v => +(100 * v / tot).toFixed(3));
  }};
  // 双栏专用：min-content 作下限 + (max-content - 下限) 水位分配。
  // 下限保证「最长的不可断片段」放得下，词就不会被劈开（Wester|n）；
  // 下限之和超过栏宽时才按比例整体压缩，这是唯一不可避免要断词的情况。
  const planWidthsPanels = (cwMax, avail, cwMin) => {{
    const n = cwMax.length;
    if (!n) return null;
    const mn = (cwMin && cwMin.length === n)
      ? cwMin
      : cwMax.map(() => Math.min(22, avail / n));
    const sumMin = mn.reduce((a, b) => a + b, 0);
    // 下限之和超过栏宽的 88% 时不硬保下限：那会把长文本列压得更窄、行更高，
    // 反而更容易整页溢出。此时回落到 sqrt 加权（宽度全用满、允许断词）。
    if (sumMin > avail * 0.88) return planWidths(cwMax, avail);
    const k = sumMin > avail ? avail / sumMin : 1;
    let w = mn.map(x => x * k);
    const rest = avail - w.reduce((a, b) => a + b, 0);
    const gap = cwMax.map((m, i) => Math.max(0, m - w[i]));
    const sg = gap.reduce((a, b) => a + b, 0);
    if (sg > 0.5 && rest > 0.5) {{
      const take = Math.min(rest, sg);
      for (let i = 0; i < n; i++) w[i] += take * gap[i] / sg;
    }}
    const tot = w.reduce((a, b) => a + b, 0);
    return w.map(v => +(100 * v / tot).toFixed(3));
  }};
  const out = [];
  const measureOne = (t, availW, panelMode) => {{
    // 克隆一份 width:max-content 的表放到屏幕外，量出每列不折行时多宽。
    const clone = t.cloneNode(true);
    clone.style.cssText = 'position:absolute;left:-20000px;top:0;'
      + 'width:max-content;max-width:none;visibility:hidden;margin:0';
    document.body.appendChild(clone);
    const fr = clone.querySelector('tr');
    const cw = fr ? [...fr.children].map(c => c.getBoundingClientRect().width) : [];
    clone.remove();
    if (!panelMode) return planWidths(cw, availW);
    // 双栏再量一遍 min-content（每列最长不可断片段的宽度）当下限
    const cl2 = t.cloneNode(true);
    cl2.style.cssText = 'position:absolute;left:-20000px;top:0;'
      + 'width:min-content;max-width:none;visibility:hidden;margin:0';
    document.body.appendChild(cl2);
    const fr2 = cl2.querySelector('tr');
    const cmin = fr2 ? [...fr2.children].map(c => c.getBoundingClientRect().width) : [];
    cl2.remove();
    return planWidthsPanels(cw, availW, cmin);
  }};

  for (const p of document.querySelectorAll('.page')) {{
    const body = p.querySelector('.body');
    if (!body) {{ out.push({{s: 1, w: null, pw: null}}); continue; }}
    const panels = [...body.querySelectorAll('.panel')];

    // 高度口径：双栏页取两栏的**较大**者（并排不是相加）；单栏页仍逐个子元素累加。
    let need = H(p.querySelector('.hdr')) + H(p.querySelector('.ftr')) + 8;
    if (panels.length) {{
      let mx = 0;
      for (const pn of panels) {{
        let h = 0;
        for (const c of pn.children) h += H(c);
        mx = Math.max(mx, h);
      }}
      for (const c of body.children) if (!c.classList.contains('panels')) need += H(c);
      need += mx;
    }} else {{
      for (const c of body.children) need += H(c);
    }}
    const s = need > AVAIL ? Math.max(0.55, (AVAIL - 4) / need) : 1.0;

    let w = null, pw = null;
    if (panels.length) {{
      // 双栏页**一律**定宽：auto 布局的列宽下限是各列 min-content 之和，
      // 半栏（约 87.5mm）里放一张宽表必然顶出栏外，而规范不允许 auto 突破它。
      // 定宽 + 百分比 colgroup 让各列之和恒等于 100%，从根上排除横向溢出。
      pw = [];
      for (const pn of panels) {{
        const t = pn.querySelector('table');
        if (!t) continue;
        const seg = parseInt(pn.dataset.seg || '-1', 10);
        const avail = pn.clientWidth;
        if (avail <= 0) continue;
        const pwid = measureOne(t, avail, true);
        if (!pwid) continue;
        // 最窄列能放几个字符（与字号无关，才是「读不读得了」的正确口径）
        const px = Math.min(...pwid) * avail / 100;
        const cell = t.querySelector('td, th') || t;
        const fsz = parseFloat(getComputedStyle(cell).fontSize) || 10.7;
        const chars = +(px / (0.56 * fsz)).toFixed(2);
        pw.push([seg, pwid, chars]);
      }}
    }} else {{
      const t = body.querySelector('table');
      const availW = body.clientWidth;
      // 阈值 4px：表格右边框的描边会落到版心线外约 1pt（1.3px），属于渲染取整，
      // 不构成溢出；真正顶出版心的表至少超出一行字宽。
      if (t && availW > 0 && t.getBoundingClientRect().width > availW + 4) {{
        w = measureOne(t, availW);
      }}
    }}
    out.push({{s: s, w: w, pw: pw}});
  }}
  return out;
}}
"""


# --------------------------------------------------------------------------- 渲染
async def render_all(jobs, workers: int):
    from playwright.async_api import async_playwright

    sem = asyncio.Semaphore(workers)
    done = {}

    async with async_playwright() as p:
        browser = await p.chromium.launch(args=["--no-sandbox", "--disable-dev-shm-usage"])

        async def one(doc_id: str, segs: list[str], meta: dict, pdf_path: Path, fix_pages):
            async with sem:
                # 视口必须等于打印版心宽度（210mm - 2*15mm = 180mm = 680px），
                # 否则屏幕测量的换行数与打印不一致，高度会相差 30% 以上。
                page = await browser.new_page(
                    viewport={"width": int((PAGE_W_MM - 30) * 96 / 25.4),
                              "height": int(AVAIL_PX)}
                )
                try:
                    html_path = HTML_DIR / f"{doc_id}.html"
                    text, n_pages = build_html(doc_id, segs, meta)
                    html_path.write_text(text, encoding="utf-8")
                    await page.goto(html_path.as_uri(), wait_until="load")

                    # 量高度 -> 缩字号，压回一页。这一步与排版引擎一致：屏幕与
                    # 打印的换行数相同（视口已设成版心宽度），高度可线性缩放。
                    shrink: dict[int, float] = {}
                    colw: dict[int, object] = {}
                    n_panel = 0
                    min_col_chars = None
                    meas = await page.evaluate(MEASURE_JS)
                    for i, m in enumerate(meas):
                        if m["s"] < 0.995:
                            shrink[i] = m["s"]
                        if m.get("pw"):
                            # 双栏页：不管当前是否已溢出，一律定宽（见 MEASURE_JS 注释）
                            panels = {int(x[0]): x[1] for x in m["pw"] if x[1]}
                            if panels:
                                colw[i] = panels
                                n_panel += 1
                                for x in m["pw"]:
                                    if len(x) > 2:
                                        min_col_chars = x[2] if min_col_chars is None else min(min_col_chars, x[2])
                        # 单栏页横向只修 --fix-json 点名的页：屏幕测量的表格宽度比打印
                        # 高约 1.17 倍（Chromium 仅在打印时启用 hyphens:auto，
                        # 屏幕下每个词的最短不可断片段更长），据此判溢出会误伤。
                        elif fix_pages and i in fix_pages and m["w"]:
                            colw[i] = m["w"]

                    if shrink or colw:
                        text2, _ = build_html(doc_id, segs, meta, shrink, colw)
                        html_path.write_text(text2, encoding="utf-8")
                        await page.goto(html_path.as_uri(), wait_until="load")

                    # 定宽后列变窄、行数变多，需补量高度再缩一次（只降不升）
                    if colw:
                        for _ in range(2):
                            meas = await page.evaluate(MEASURE_JS)
                            changed = False
                            for i, m in enumerate(meas):
                                if i in colw and m["s"] < 0.995 and m["s"] < shrink.get(i, 1.0) - 0.01:
                                    shrink[i] = m["s"]
                                    changed = True
                            if not changed:
                                break
                            text2, _ = build_html(doc_id, segs, meta, shrink, colw)
                            html_path.write_text(text2, encoding="utf-8")
                            await page.goto(html_path.as_uri(), wait_until="load")

                    await page.pdf(
                        path=str(pdf_path),
                        print_background=True,
                        prefer_css_page_size=True,
                        display_header_footer=False,
                    )
                    done[doc_id] = {
                        "n_pages": n_pages,
                        "shrink": [shrink.get(i, 1.0) for i in range(n_pages)],
                        "n_fixed_pages": sum(1 for i in colw if isinstance(colw[i], list)),
                        "n_panel_pages": n_panel,
                        "min_col_chars": min_col_chars,
                    }
                except Exception as e:
                    print(f"[FAIL] {doc_id}: {type(e).__name__}: {e}", file=sys.stderr)
                finally:
                    await page.close()

        await asyncio.gather(*(one(*j) for j in jobs))
        await browser.close()
    return done


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--docs", nargs="*", help="只渲染指定 doc id")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--fix-json", help="只对指定页改定宽列（由 check_pdf_margins.py 生成）")
    ap.add_argument(
        "--dataset",
        default="dataset_sql_v2",
        help="数据目录名（相对仓库根）。两表并排变体用 dataset_sql_v2_2up",
    )
    args = ap.parse_args()

    global DOC_DIR, HTML_DIR, PDF_DIR
    ds = BASE / args.dataset
    DOC_DIR, HTML_DIR, PDF_DIR = ds / "documents", ds / "documents_html", ds / "documents_pdf"

    fixmap: dict[str, list[int]] = {}
    if args.fix_json:
        raw = json.loads(Path(args.fix_json).read_text(encoding="utf-8"))
        fixmap = {k: sorted({int(x) for x in v}) for k, v in raw.items()}
        print(f"--fix-json: {len(fixmap)} 篇 / {sum(len(v) for v in fixmap.values())} 页")

    metas = sorted(DOC_DIR.glob("*.meta.json"))
    if args.docs:
        want = set(args.docs)
        metas = [m for m in metas if m.name.replace(".meta.json", "") in want]
    elif fixmap:
        # 只重渲清单里的文档
        metas = [m for m in metas if m.name.replace(".meta.json", "") in fixmap]
    if args.limit:
        metas = metas[: args.limit]
    if not metas:
        raise SystemExit("没有匹配的文档")

    HTML_DIR.mkdir(parents=True, exist_ok=True)
    PDF_DIR.mkdir(parents=True, exist_ok=True)

    jobs, manifest = [], []
    t0 = time.time()
    for mp in metas:
        doc_id = mp.name.replace(".meta.json", "")
        meta = json.loads(mp.read_text(encoding="utf-8"))
        raw = json.loads(mp.with_name(doc_id + ".json").read_text(encoding="utf-8"))
        segs = raw["segments"] if isinstance(raw, dict) else raw
        if len(segs) != len(meta["segments"]):
            print(f"[SKIP] {doc_id}: segs {len(segs)} != meta {len(meta['segments'])}", file=sys.stderr)
            continue

        n_visual = len(build_visual_pages(segs, meta))
        jobs.append((doc_id, segs, meta, PDF_DIR / f"{doc_id}.pdf", fixmap.get(doc_id)))

        hz = set(meta.get("hazards", []))
        manifest.append(
            {
                "doc": doc_id,
                "split": meta["split"],
                "n_pages_meta": meta["n_pages"],
                "n_pages_visual": n_visual,
                "n_segments": len(segs),
                "n_tables": len(meta.get("tables", [])),
                "hazards": sorted(hz),
            }
        )

    print(f"待渲染 {len(jobs)} 篇，并发 {args.workers}", flush=True)
    done = asyncio.run(render_all(jobs, args.workers))

    try:
        import fitz
    except ImportError:
        fitz = None

    bad_page, missing = [], []
    for rec in manifest:
        info = done.get(rec["doc"], {})
        shrink = info.get("shrink", [])
        rec["n_shrunk_pages"] = sum(1 for k in shrink if k < 0.995)
        rec["min_scale"] = round(min(shrink, default=1.0), 3)
        rec["n_fixed_pages"] = info.get("n_fixed_pages", 0)
        rec["n_panel_pages"] = info.get("n_panel_pages", 0)
        rec["min_col_chars"] = info.get("min_col_chars")
        pdf = PDF_DIR / f"{rec['doc']}.pdf"
        if not pdf.exists():
            rec["n_pages_pdf"] = None
            missing.append(rec["doc"])
            continue
        rec["size_kb"] = round(pdf.stat().st_size / 1024, 1)
        if fitz is not None:
            with fitz.open(pdf) as d:
                rec["n_pages_pdf"] = d.page_count
            if rec["n_pages_pdf"] != rec["n_pages_visual"]:
                bad_page.append((rec["doc"], rec["n_pages_visual"], rec["n_pages_pdf"]))

    # 只重渲部分文档（--docs / --fix-json）时按 doc 合并，别把全量清单冲掉
    man_path = PDF_DIR / "render_manifest.json"
    if man_path.exists() and len(metas) < 900:
        try:
            old = {r["doc"]: r for r in json.loads(man_path.read_text(encoding="utf-8"))}
        except Exception:
            old = {}
        for r in manifest:
            old[r["doc"]] = r
        manifest = [old[k] for k in sorted(old)]
    man_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8"
    )

    print(f"\n完成 {len(done)} 篇，用时 {time.time() - t0:.1f}s -> {PDF_DIR}")
    if fitz is not None:
        ok = [r for r in manifest if r.get("n_pages_pdf") == r["n_pages_visual"]]
        print(f"页数符合视觉页设计：{len(ok)}/{len(manifest)}")
        n_fix = sum(r.get("n_fixed_pages", 0) for r in manifest)
        if n_fix:
            docs_fix = [r["doc"] for r in manifest if r.get("n_fixed_pages")][:8]
            print(f"横向顶出版心、已改定宽列：{n_fix} 页（{docs_fix}）")
        if bad_page:
            print(f"页数偏差 {len(bad_page)} 篇（内容溢出，多为宽表）：{bad_page[:5]}")
    if missing:
        print(f"缺失 {len(missing)} 篇：{missing[:5]}")


if __name__ == "__main__":
    main()
