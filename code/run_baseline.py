#!/usr/bin/env python3
"""本地模型 baseline 推理：v2 数据 -> preds/*.jsonl。

五种输入表示（对应实验设计里的 A 线矩阵）
------------------------------------------
  direct        整篇文档全部片段，线性顺序
  oracle        只给 gold 证据段（上界参考，不是真实方法）
  oracle_merge  只给 gold 证据段，且把跨页碎片拼成一张连续表（重构上界）
  random        随机抽与 gold 等量的段（下界参考）
  rag           关键词检索 top-k 段（BM25 风格，无外部依赖）

`oracle` 与 `oracle_merge` 的差别**只有一处**：碎片有没有被粘回去。
两者的段集合完全相同，所以 `oracle_merge - oracle` 就是「重构」本身的贡献，
不掺检索收益，也不掺「多给或少给信息」的收益。这是隔离重构变量的唯一办法。

所有表示共用同一套 prompt 模板与解码参数，保证差异只来自「喂了什么」，
不来自 prompt 工程。

用法
----
    python utils/run_baseline.py --mode direct --split test \
        --base-url http://127.0.0.1:8100/v1 --model qwen2.5-7b \
        --out preds/direct_test.jsonl
"""
from __future__ import annotations

import argparse
import asyncio
import json
import math
import random
import re
import sys
import time
from collections import Counter
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent

SYSTEM = (
    "You answer questions about the content of a document. "
    "The document text may contain tables that were split across pages; "
    "a continuation page repeats the header row. "
    "Reply with the answer value only. Do not explain."
)
USER = """<document>
{document}
</document>

Question: {question}

Answer with the exact value only."""


def load_doc(data_dir: Path, doc: str) -> list[str]:
    return json.loads((data_dir / "documents" / (doc + ".json")).read_text(encoding="utf-8"))


TOKEN_RE = re.compile(r"[0-9a-zA-Z]+")


def bm25_rank(segs: list[str], query: str, k: int) -> list[int]:
    """极简 BM25：够用于「按关键词捞片段」这个对照，不引入额外依赖。"""
    q = [t.lower() for t in TOKEN_RE.findall(query)]
    if not q:
        return list(range(min(k, len(segs))))
    qs = list(dict.fromkeys(q))
    toks = [[t.lower() for t in TOKEN_RE.findall(s)] for s in segs]
    N = len(segs)
    avgdl = sum(len(t) for t in toks) / max(1, N)
    df = Counter()
    for t in toks:
        for w in qs:
            if w in t:
                df[w] += 1
    scores = []
    k1, b = 1.5, 0.75
    for i, t in enumerate(toks):
        tf = Counter(t)
        s = 0.0
        for w in qs:
            if tf[w] == 0:
                continue
            idf = math.log(1 + (N - df[w] + 0.5) / (df[w] + 0.5))
            s += idf * tf[w] * (k1 + 1) / (tf[w] + k1 * (1 - b + b * len(t) / avgdl))
        scores.append((s, i))
    scores.sort(key=lambda x: (-x[0], x[1]))
    return [i for s, i in scores[:k] if s > 0] or [i for _, i in scores[:k]]


SEP_RE = re.compile(r"^\|[\s:|-]+\|?$")


def _split_table(seg: str):
    """片段 -> (表头行, 分隔行, 数据行)；不是表格返回 None。

    markdown 表头后面必然跟 `| --- |` 分隔行。续排片段有表头，纯行续排没有，
    这个特征比「第一行是不是数据」可靠得多——表头里也是可以出现空列的。
    """
    rows = [l.strip() for l in seg.split("\n") if l.strip().startswith("|")]
    if not rows:
        return None
    if len(rows) >= 2 and SEP_RE.match(rows[1]):
        return rows[0], rows[1], rows[2:]
    return None, None, rows


def _cols(line: str) -> list[str]:
    return [c.strip() for c in line.strip().strip("|").split("|")]


def merge_tables(fact: dict, segs: list[str]) -> str:
    """把 gold 证据段里的跨页表格碎片粘成连续表。

    规则只有一条：**相邻且表头相同的续页片段，丢掉重复表头，用单换行接上。**
    不猜「哪几段属于同一张原表」，因此不存在拼错行的风险；表头不同的片段一律
    原样保留，宁可少拼也不乱拼。hsplit 被切开的两半表头不同，这里不会合并——
    那是已知局限，单独统计，不混进这条结论。
    """
    ids = sorted(set(fact["evidence_segment_ids"]))
    parts: list[tuple[str, str]] = []
    prev_head: tuple[str, ...] | None = None
    for i in ids:
        if not (0 <= i < len(segs)):
            continue
        seg = segs[i]
        p = _split_table(seg)
        if p is None:
            parts.append(("\n\n", seg))
            prev_head = None
            continue
        head, sep, body = p
        if head is None:
            parts.append(("\n" if prev_head is not None else "\n\n", "\n".join(body)))
            continue
        key = tuple(_cols(head))
        if prev_head is not None and key == prev_head:
            parts.append(("\n", "\n".join(body)))
        else:
            parts.append(("\n\n", "\n".join([head, sep] + body)))
        prev_head = key
    out = []
    for j, (joiner, txt) in enumerate(parts):
        if j:
            out.append(joiner)
        out.append(txt)
    return "".join(out)


# 表题：「Table 3: wtq.table_572_prev (previous period)」这类。它是**硬边界**：
# 文档里经常并排放两期同 schema 的表（本期 + 上一期），表头完全一样，
# 只按表头分组会把两张表并成一张，于是 COUNT 多算几行。
TABLE_CAPTION = re.compile(r"^\s*(?:Table|TABLE)\s+\d+\s*[:：]", re.I)

# 无表题时的替代边界规则（诊断用；主流程保持 "none"，行为不变）。
#
# 表题缺失时，光靠「表头签名相同」不足以判「同一张表」——文档里并排的两期表
# 表头完全一样。这里试两种不依赖表题的信号：
#   ratio : 后一段行数远超前一段 → 不是续页（续页的上一页必然是满页）
#   fill  : 后一段只有一两行 → 单独成表
# 注意：文档本身有表题时**不启用**，否则就变成用规则去覆盖已知正确的表题。
BOUNDARY = {"rule": "none", "th": 1.5}


def _nrows(seg: str) -> int:
    return sum(1 for l in seg.split("\n") if l.strip().startswith("|"))


def _last_table_rows(segs: list[str], idx: list[int]) -> int:
    """组内最后一个**含表格行**的段的行数：idx 末尾常常是页噪段，行数为 0。"""
    for i in reversed(idx):
        n = _nrows(segs[i])
        if n:
            return n
    return 0


def group_tables(segs: list[str]) -> list[dict]:
    """把段聚成「表」：相邻且表头签名相同的表格段算一张；无表头的段并入前一张表。

    这是结构重构的产物，也是表级检索能够成立的前提——没有它就不知道哪几段是一张表。
    表题出现即封口：它明确宣告「从这里开始是另一张表」，比表头签名更可靠。
    """
    groups: list[dict] = []
    pending: list[int] = []      # 表题所在段：归给下一张表
    use_rule = BOUNDARY["rule"] != "none" and not any(
        TABLE_CAPTION.match(x.strip()) for x in segs)
    for i, s in enumerate(segs):
        if TABLE_CAPTION.match(s.strip()):
            pending = [i]
            continue
        rows = [l.strip() for l in s.split("\n") if l.strip().startswith("|")]
        if not rows:
            if groups and not pending:
                groups[-1]["idx"].append(i)
            continue
        if len(rows) >= 2 and SEP_RE.match(rows[1]):
            sig = tuple(c.strip() for c in rows[0].strip().strip("|").split("|"))
        else:
            if groups and not pending:
                groups[-1]["idx"].append(i)
                continue
            sig = ("<nohead>",)
        merge = bool(groups) and groups[-1]["sig"] == sig and not pending
        if merge and use_rule:
            prev = _last_table_rows(segs, groups[-1]["idx"])
            cur = _nrows(s)
            if BOUNDARY["rule"] == "ratio" and cur > BOUNDARY["th"] * max(1, prev):
                merge = False
            elif BOUNDARY["rule"] == "fill" and cur <= 2:
                merge = False
        if merge:
            groups[-1]["idx"].append(i)
        else:
            groups.append({"sig": sig, "idx": pending + [i]})
            pending = []
    return groups


TOKEN_ALL = re.compile(r"[0-9a-zA-Z]+")
NUMERIC_CELL = re.compile(r"^-?[\d,]+(?:\.\d+)?$")


def _all_tokens(s: str) -> list[str]:
    return [t.lower() for t in TOKEN_ALL.findall(s)]


def bm25_scores(texts: list[str], query: str) -> list[float]:
    """与 bm25_rank 同一套参数，但返回分数——融合时不能只有排序。"""
    qs = list(dict.fromkeys(_all_tokens(query)))
    if not qs or not texts:
        return [0.0] * len(texts)
    toks_list = [_all_tokens(t) for t in texts]
    n = len(texts)
    avgdl = sum(len(t) for t in toks_list) / max(1, n)
    df = Counter()
    for t in toks_list:
        for w in qs:
            if w in t:
                df[w] += 1
    k1, b = 1.5, 0.75
    out = []
    for t in toks_list:
        tf = Counter(t)
        s = 0.0
        for w in qs:
            if tf[w] == 0:
                continue
            idf = math.log(1 + (n - df[w] + 0.5) / (df[w] + 0.5))
            s += idf * tf[w] * (k1 + 1) / (tf[w] + k1 * (1 - b + b * len(t) / avgdl))
        out.append(s)
    return out


def group_profiles(segs: list[str], groups: list[dict]) -> list[dict]:
    """每张表的两个集合：列名 token（来自表头签名）、单元格取值 token。

    这两样都只有把表重建出来才拿得到，所以它们是「结构感知检索」的全部依据。
    """
    profs = []
    for g in groups:
        cols: set[str] = set()
        for c in g["sig"]:
            if c != "<nohead>":
                cols.update(_all_tokens(c))
        vals: set[str] = set()
        for i in g["idx"]:
            rows = [l.strip() for l in segs[i].split("\n") if l.strip().startswith("|")]
            body = rows[2:] if len(rows) >= 2 and SEP_RE.match(rows[1]) else rows
            for line in body:
                for cell in line.strip().strip("|").split("|"):
                    cell = cell.strip()
                    if cell and not NUMERIC_CELL.match(cell):
                        vals.update(_all_tokens(cell))
        profs.append({"cols": cols, "vals": vals})
    return profs


# 表题里标记「上一期」的说法。这类表与本期表往往同 schema、同列名，
# 打分完全分不开，但内容对不上——它就是 count 多算几行的元凶。
PREV_PERIOD = re.compile(r"_prev\b|previous|prior period|last period", re.I)


def struct_table_scores(segs: list[str], groups: list[dict], question: str,
                        w_bm25: float = 0.5, w_col: float = 3.0,
                        w_val: float = 1.0, w_cap: float = 1.5) -> list[float]:
    """结构感知的表打分：词面 BM25 + 列名命中 + 取值命名中。

    列名权重给得最高，因为问题的过滤条件几乎总是以列名形式出现
    （"country_code = VEN"），而列名只存在于表头——段级检索根本看不到它。
    """
    texts = ["\n".join(segs[i] for i in g["idx"]) for g in groups]
    bm = bm25_scores(texts, question)
    profs = group_profiles(segs, groups)
    qtok = list(dict.fromkeys(_all_tokens(question)))
    qset = set(qtok)
    df_val = {q: sum(1 for p in profs if q in p["vals"]) for q in qset}
    mx = max(bm) if bm else 0.0
    out = []
    for gi, p in enumerate(profs):
        s = w_bm25 * (bm[gi] / mx if mx else 0.0)
        s += w_col * (len(qset & p["cols"]) / max(1, len(qset)))
        vs = 0.0
        for q in qset:
            if q in p["vals"] and len(q) >= 2:
                # 稀有值更有区分力：文档里每张表都有 "yes" 这种值时不该加分。
                vs += math.log(1 + len(groups) / (1 + df_val[q]))
        s += w_val * (vs / max(1, len(qset)))
        # 表题信号：题面没提「上一期」时，压掉标着 previous 的表。
        # 这是唯一能把同 schema 的两期表分开的信号——列名、取值全都一样。
        if w_cap and not PREV_PERIOD.search(question):
            cap = " ".join(segs[i] for i in groups[gi]["idx"]
                           if TABLE_CAPTION.match(segs[i].strip()))
            if PREV_PERIOD.search(cap):
                s -= w_cap
        out.append(s)
    return out


def select_tables(segs: list[str], question: str, k: int, mode: str = "struct") -> list[dict]:
    """按指定打分方式取 top-k 张表。返回 group 列表（按分数降序）。"""
    groups = group_tables(segs)
    if not groups:
        return []
    if mode == "struct":
        sc = struct_table_scores(segs, groups, question)
    else:
        texts = ["\n".join(segs[i] for i in g["idx"]) for g in groups]
        sc = bm25_scores(texts, question)
    order = sorted(range(len(groups)), key=lambda gi: (-sc[gi], gi))
    return [groups[gi] for gi in order[:k] if sc[gi] > 0] or [groups[order[0]]]


def table_rag_input(fact: dict, segs: list[str], k: int) -> str:
    """表级检索：以整张表为单位打分，取 top-k 张表，再按文档顺序展开成段。

    与段级的唯一差别是检索单元。之所以要有这一档：段级检索里续页段不含列名，
    查询列值时拿不到分；表级则天然把表头和数据行绑在一起。
    """
    groups = group_tables(segs)
    if not groups:
        return "\n\n".join(segs)
    texts = ["\n".join(segs[i] for i in g["idx"]) for g in groups]
    order = bm25_rank(texts, fact["question"], k)
    picked = sorted(i for gi in order for i in groups[gi]["idx"])
    return "\n\n".join(segs[i] for i in picked)


def build_input(fact: dict, segs: list[str], mode: str, k: int, rng: random.Random,
                table_k: int = 2) -> str:
    if mode == "direct":
        return "\n\n".join(segs)
    if mode == "oracle":
        ids = sorted(set(fact["evidence_segment_ids"]))
        return "\n\n".join(segs[i] for i in ids if 0 <= i < len(segs))
    if mode == "oracle_merge":
        return merge_tables(fact, segs)
    if mode == "table_rag":
        return table_rag_input(fact, segs, table_k)
    if mode == "random":
        n = max(1, len(set(fact["evidence_segment_ids"])))
        ids = sorted(rng.sample(range(len(segs)), min(n, len(segs))))
        return "\n\n".join(segs[i] for i in ids)
    if mode == "rag":
        ids = sorted(bm25_rank(segs, fact["question"], k))
        return "\n\n".join(segs[i] for i in ids)
    raise ValueError("unknown mode " + mode)


async def run(args: argparse.Namespace) -> int:
    from openai import AsyncOpenAI

    data_dir = Path(args.data)
    facts = json.loads((data_dir / "facts.json").read_text(encoding="utf-8"))
    if args.split != "all":
        facts = [f for f in facts if f["split"] == args.split]
    # 按文档排序：同一篇文档的问题相邻发出，vLLM 的 prefix cache 才能复用
    # 那段长前缀。一篇文档平均 4.3 个问题，命中后 prefill 省 3/4。
    # 排序必须放在 limit 之前，否则小样本会横跨很多文档、命中率骤降。
    facts.sort(key=lambda f: (f["filename"], f["fact_id"]))
    if args.limit:
        facts = facts[: args.limit]

    doc_cache: dict[str, list[str]] = {}

    def get_doc(name: str) -> list[str]:
        if name not in doc_cache:
            doc_cache[name] = load_doc(data_dir, name)
        return doc_cache[name]

    client = AsyncOpenAI(base_url=args.base_url, api_key=args.api_key)
    # Qwen3/Qwen3.5 默认先输出 思考 段，96 token 的预算会被它吃光，答案直接截断。
    # 统一在 chat template 层关掉，而不是靠 prompt 里写 /no_think——后者对
    # 不同小版本模板的生效条件不一致，会让不同模型之间的对比不可比。
    extra = {} if args.allow_think else {"chat_template_kwargs": {"enable_thinking": False}}
    rng = random.Random(args.seed)
    sem = asyncio.Semaphore(args.concurrency)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done = 0
    trunc = 0
    t0 = time.time()
    lock = asyncio.Lock()

    async def one(f: dict, fh) -> None:
        nonlocal done, trunc
        doc = Path(f["filename"]).name.replace(".json", "")
        segs = get_doc(doc)
        ctx = build_input(f, segs, args.mode, args.topk, rng, args.table_k)
        cut = len(ctx) > args.max_chars
        if cut:
            # 硬截断是保底，正常不应触发（最长文档 78k 字符，阈值 120k）
            ctx = ctx[: args.max_chars]
        prompt = USER.format(document=ctx, question=f["question"])
        async with sem:
            last = None
            for attempt in range(args.retries):
                try:
                    r = await client.chat.completions.create(
                        model=args.model,
                        messages=[{"role": "system", "content": SYSTEM},
                                  {"role": "user", "content": prompt}],
                        max_tokens=args.max_tokens,
                        temperature=0.0,
                        extra_body=extra,
                    )
                    pred = (r.choices[0].message.content or "").strip()
                    usage = r.usage
                    rec = {
                        "fact_id": f["fact_id"],
                        "pred": pred,
                        "n_chars": len(ctx),
                        "cut": cut,
                        "n_prompt_tokens": getattr(usage, "prompt_tokens", None),
                        "n_completion_tokens": getattr(usage, "completion_tokens", None),
                        "finish": r.choices[0].finish_reason,
                    }
                    if rec["finish"] == "length":
                        trunc += 1
                    break
                except Exception as e:  # 长文档超上下文 / 服务瞬断
                    last = e
                    await asyncio.sleep(1.5 * (attempt + 1))
            else:
                rec = {"fact_id": f["fact_id"], "pred": "", "error": str(last)[:300]}
        async with lock:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fh.flush()
            done += 1
            if done % 100 == 0:
                el = time.time() - t0
                print("  %d/%d  %.1f 条/s  用时 %.0fs" % (done, len(facts), done / el, el),
                      flush=True)

    print("mode=%s split=%s n=%d model=%s" % (args.mode, args.split, len(facts), args.model))
    with out_path.open("w", encoding="utf-8") as fh:
        await asyncio.gather(*[one(f, fh) for f in facts])

    el = time.time() - t0
    print("完成 %d 条，用时 %.0fs (%.2f 条/s)，截断 %d 条 -> %s"
          % (done, el, done / max(el, 1e-9), trunc, out_path))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(BASE / "dataset_sql_v2"))
    ap.add_argument("--facts", help="覆盖 facts 路径（默认 <data>/facts.json）")
    ap.add_argument("--mode", default="direct",
                    choices=["direct", "oracle", "oracle_merge", "random", "rag", "table_rag"])
    ap.add_argument("--split", default="test", choices=["train", "val", "test", "all"])
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--topk", type=int, default=15, help="rag 模式的片段数")
    ap.add_argument("--table-k", type=int, default=2, help="table_rag 模式的表数")
    ap.add_argument("--base-url", default="http://127.0.0.1:8100/v1")
    ap.add_argument("--api-key", default="EMPTY")
    ap.add_argument("--model", required=True)
    ap.add_argument("--concurrency", type=int, default=24)
    ap.add_argument("--max-tokens", type=int, default=96)
    ap.add_argument("--allow-think", action="store_true",
                    help="保留模型自带的思考段（默认关闭，Qwen3 系列必须关，否则答案被截断）")
    ap.add_argument("--max-chars", type=int, default=120000,
                    help="喂给模型的文档字符上限，超了硬截断（保底，正常不触发）")
    ap.add_argument("--retries", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    if args.facts:
        args.data = str(Path(args.facts).parent)
    return asyncio.run(run(args))


if __name__ == "__main__":
    sys.exit(main())
