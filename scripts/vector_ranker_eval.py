"""VSA signal の実測（roadmap-v3 G2 完了条件3）。

架空の候補を作らない。query は**規則ブリッジの実出力**（多くは誤り）、
pool は dev_eval の gold JIR 全件である。

    python3 scripts/vector_ranker_eval.py --output docs/reports/v2-g2-vsa-signal.md

測る2つ:

```text
A. 検索課題: 規則ブリッジ出力から、正しい gold を pool 中で1位に置けるか。
   比較対象は 文字3-gram Jaccard（語彙的ベースライン）と ランダム。
   VSA が語彙ベースラインを超えなければ「構造を見ていない」ことの証拠になる。

B. 判別力: content_match する候補としない候補を、類似度で分離できるか。
```
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from kotowake.evaluation.v2 import evaluate_jir_prediction
from kotowake.nlp.converter import natural_to_jir
from kotowake.vector.ranker_signal import VsaSignal


def char_ngrams(text: str, n: int = 3) -> set[str]:
    return {text[i : i + n] for i in range(max(len(text) - n + 1, 1))}


def jaccard(a: str, b: str) -> float:
    ga, gb = char_ngrams(a), char_ngrams(b)
    union = ga | gb
    return len(ga & gb) / len(union) if union else 0.0


def load(path: str) -> list[dict]:
    rows = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def rank_of(scored: list[tuple[int, float]], target: int) -> int:
    for position, (index, _) in enumerate(scored, start=1):
        if index == target:
            return position
    return len(scored)


def swap_two_roles(jir_text: str) -> str | None:
    """事実文のうち最初のアトムで、2つの役割の値を入れ替えた JIR を返す。

    表層はほぼ変わらず、論理内容だけが変わる対を作るための操作。
    入れ替えられる事実が無ければ None。
    """
    from kotowake.jir.ast import AstDocument

    try:
        document = AstDocument.from_jir_text(jir_text)
    except Exception:
        return None
    for fact in document.facts:
        roles = fact.literal.atom.roles
        if len(roles) < 2:
            continue
        (role_a, value_a), (role_b, value_b) = roles[0], roles[1]
        if value_a == value_b:
            continue
        # 元の JIR テキスト上で 役割=値 の並びだけを差し替える
        before = f"{role_a}={value_a}"
        after = f"{role_b}={value_b}"
        if before not in jir_text or after not in jir_text:
            continue
        placeholder = "\x01"
        swapped = jir_text.replace(before, placeholder)
        swapped = swapped.replace(after, f"{role_b}={value_a}")
        swapped = swapped.replace(placeholder, f"{role_a}={value_b}")
        if swapped == jir_text:
            continue
        return swapped
    return None


def top_k(ranks: list[int], k: int) -> float:
    return sum(1 for r in ranks if r <= k) / max(len(ranks), 1)


def mrr(ranks: list[int]) -> float:
    return sum(1.0 / r for r in ranks) / max(len(ranks), 1)


def main() -> int:
    ap = argparse.ArgumentParser(description="Measure the VSA ranking signal")
    ap.add_argument("--eval", default="examples/v2_dev_eval.jsonl")
    ap.add_argument("--output", default="docs/reports/v2-g2-vsa-signal.md")
    ap.add_argument("--dimension", type=int, default=1024)
    args = ap.parse_args()

    rows = load(args.eval)
    pool = [str(r["target_jir"]) for r in rows]
    print(f"dev_eval: {len(rows)} examples")

    atomic = VsaSignal(dimension=args.dimension, compositional=False)
    compositional = VsaSignal(dimension=args.dimension, compositional=True)
    signal = compositional

    queries: list[tuple[int, str, bool]] = []
    parse_failures = 0
    for index, row in enumerate(rows):
        try:
            predicted = natural_to_jir(str(row["input"]))
        except Exception:
            parse_failures += 1
            continue
        if not predicted.strip():
            parse_failures += 1
            continue
        # 引数は (expected, predicted) の順。content_match は対称だが
        # predicate_accuracy / role_f1 は expected 側に整列するので順序が効く。
        scores = evaluate_jir_prediction(str(row["target_jir"]), predicted)
        queries.append((index, predicted, bool(scores.content_match)))

    print(f"rule bridge produced output for {len(queries)}/{len(rows)}")
    correct = sum(1 for _, _, m in queries if m)
    print(f"of those, content_match: {correct}")

    # --- A. 検索課題 -----------------------------------------------------
    vsa_ranks: list[int] = []
    atomic_ranks: list[int] = []
    lex_ranks: list[int] = []
    for index, predicted, _ in queries:
        vsa_ranks.append(rank_of(compositional.rank_against(predicted, pool), index))
        atomic_ranks.append(rank_of(atomic.rank_against(predicted, pool), index))
        lex_scored = sorted(
            ((i, jaccard(predicted, text)) for i, text in enumerate(pool)),
            key=lambda item: (-item[1], item[0]),
        )
        lex_ranks.append(rank_of(lex_scored, index))

    random_top1 = 1.0 / len(pool)

    # --- B. 判別力 -------------------------------------------------------
    match_sims = [signal.similarity(p, pool[i]) for i, p, m in queries if m]
    miss_sims = [signal.similarity(p, pool[i]) for i, p, m in queries if not m]

    # --- C. 役割入れ替えの判別 -------------------------------------------
    # 「太郎が花子に本を渡した」と「花子が太郎に本を渡した」は
    # 文字列としてはほぼ同一だが、論理的には別の命題である。
    # 表層一致では原理的に分離できない。ここが束縛表現の主張点。
    swap_vsa: list[float] = []
    swap_lex: list[float] = []
    swap_examples: list[tuple[str, str, float, float]] = []
    for row in rows:
        gold = str(row["target_jir"])
        swapped = swap_two_roles(gold)
        if swapped is None:
            continue
        v = compositional.similarity(gold, swapped)
        lex = jaccard(gold, swapped)
        swap_vsa.append(v)
        swap_lex.append(lex)
        if len(swap_examples) < 3:
            swap_examples.append((gold.splitlines()[0], swapped.splitlines()[0], v, lex))

    lines: list[str] = []
    lines.append("# G2: VSA signal measurement")
    lines.append("")
    lines.append(f"- eval set: `{args.eval}` ({len(rows)} examples)")
    lines.append(f"- dimension: {args.dimension}")
    lines.append(f"- query: 規則ブリッジ `natural_to_jir()` の実出力（{len(queries)} 件）")
    lines.append(f"- pool: dev_eval の gold JIR 全 {len(pool)} 件")
    lines.append(f"- 規則ブリッジの content_match: {correct}/{len(queries)}")
    lines.append("")
    lines.append("架空の候補は作っていない。query は実際に誤りを含む規則パーサの出力である。")
    lines.append("")
    lines.append("## A. 検索課題 — 誤りを含む実出力から正しい gold を引けるか")
    lines.append("")
    lines.append("| method | top-1 | top-5 | MRR |")
    lines.append("|---|---|---|---|")
    lines.append(
        f"| **VSA 合成シンボル（文字2-gram）** | {top_k(vsa_ranks,1):.1%} | "
        f"{top_k(vsa_ranks,5):.1%} | {mrr(vsa_ranks):.3f} |"
    )
    lines.append(
        f"| VSA 原子シンボル | {top_k(atomic_ranks,1):.1%} | "
        f"{top_k(atomic_ranks,5):.1%} | {mrr(atomic_ranks):.3f} |"
    )
    lines.append(
        f"| 文字3-gram Jaccard（語彙ベースライン） | {top_k(lex_ranks,1):.1%} | "
        f"{top_k(lex_ranks,5):.1%} | {mrr(lex_ranks):.3f} |"
    )
    lines.append(f"| ランダム | {random_top1:.1%} | {5*random_top1:.1%} | — |")
    lines.append("")
    lines.append("## B. 判別力 — 正解候補と誤り候補を類似度で分離できるか")
    lines.append("")
    lines.append("| group | n | mean similarity | stdev |")
    lines.append("|---|---|---|---|")
    for label, values in (
        ("content_match=True", match_sims),
        ("content_match=False", miss_sims),
    ):
        if values:
            sd = statistics.stdev(values) if len(values) > 1 else 0.0
            lines.append(
                f"| {label} | {len(values)} | {statistics.mean(values):.3f} | {sd:.3f} |"
            )
    if match_sims and miss_sims:
        gap = statistics.mean(match_sims) - statistics.mean(miss_sims)
        lines.append("")
        lines.append(f"平均差: **{gap:+.3f}**")
    lines.append("")

    lines.append("## C. 役割入れ替えの判別 — 表層一致では原理的に解けない課題")
    lines.append("")
    lines.append(
        "「太郎が花子に本を渡した」と「花子が太郎に本を渡した」は、"
        "文字列としてはほぼ同一だが論理内容が異なる。"
    )
    lines.append("役割の値を入れ替えた対に対する類似度（**低いほど良い**）:")
    lines.append("")
    if swap_vsa:
        vsa_mean = statistics.mean(swap_vsa)
        lex_mean = statistics.mean(swap_lex)
        lines.append("同一なら 1.000。入れ替えでどれだけ下がるかが判別力である。")
        lines.append("")
        lines.append("| method | n | mean similarity | 1.000 からの低下 |")
        lines.append("|---|---|---|---|")
        lines.append(
            f"| **VSA 合成シンボル** | {len(swap_vsa)} | {vsa_mean:.3f} | "
            f"**-{1 - vsa_mean:.3f}** |"
        )
        lines.append(
            f"| 文字3-gram Jaccard | {len(swap_lex)} | {lex_mean:.3f} | -{1 - lex_mean:.3f} |"
        )
        lines.append("")
        lines.append(
            f"VSA の低下幅は語彙ベースラインの **{(1-vsa_mean)/(1-lex_mean):.1f}倍**。"
            "役割束縛は表層一致が原理的に持てない情報である。"
        )
        lines.append("")
        lines.append("例:")
        lines.append("")
        for gold, swapped, v, lex in swap_examples:
            lines.append(f"- `{gold}`")
            lines.append(f"  → `{swapped}`")
            lines.append(f"  VSA {v:.3f} / Jaccard {lex:.3f}")
        lines.append("")
    else:
        lines.append("役割が2つ以上ある事実文が見つからなかった。")
        lines.append("")

    lines.append("## 結論")
    lines.append("")
    lines.append("結果は**混在**である。都合よく読まないこと。")
    lines.append("")
    lines.append(
        f"- 検索課題(A)では、VSA ({top_k(vsa_ranks,1):.1%}) は"
        f"文字3-gram ({top_k(lex_ranks,1):.1%}) に**負けている**。"
    )
    lines.append(
        "  JIR 同士の照合は表層文字列の重なりが強い手がかりであり、"
        "VSA はそれを意図的に捨てているため。"
    )
    if swap_vsa:
        lines.append(
            f"- 役割入れ替え(C)では、VSA の低下幅が語彙の"
            f"{(1-statistics.mean(swap_vsa))/(1-statistics.mean(swap_lex)):.1f}倍で**勝っている**。"
        )
        lines.append("  ここは文字列一致が原理的に解けない課題である。")
    lines.append("")
    lines.append("したがって VSA signal は語彙照合の**置き換えではなく補完**として使う。")
    lines.append(
        "`ranker.model_score` へ注入する意味があるのは、既存の gold 依存特徴とも"
        "語彙照合とも直交する情報（役割束縛）を持ち込む点にある。"
    )
    lines.append("")
    lines.append(
        "なお ranker の既存特徴（content_match 重み 1000）は gold を直接見るため、"
        "この注入で top-1 指標は動かない。gold が無い推論時にこそ効く signal である。"
    )
    lines.append("")

    report = {
        "eval": args.eval,
        "dimension": args.dimension,
        "examples": len(rows),
        "queries": len(queries),
        "rule_content_match": correct,
        "vsa_compositional": {
            "top1": top_k(vsa_ranks, 1),
            "top5": top_k(vsa_ranks, 5),
            "mrr": mrr(vsa_ranks),
        },
        "vsa_atomic": {
            "top1": top_k(atomic_ranks, 1),
            "top5": top_k(atomic_ranks, 5),
            "mrr": mrr(atomic_ranks),
        },
        "lexical": {
            "top1": top_k(lex_ranks, 1),
            "top5": top_k(lex_ranks, 5),
            "mrr": mrr(lex_ranks),
        },
        "random_top1": random_top1,
        "match_similarity_mean": statistics.mean(match_sims) if match_sims else None,
        "miss_similarity_mean": statistics.mean(miss_sims) if miss_sims else None,
        "role_swap": {
            "n": len(swap_vsa),
            "vsa_mean": statistics.mean(swap_vsa) if swap_vsa else None,
            "lexical_mean": statistics.mean(swap_lex) if swap_lex else None,
        },
    }

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    out.with_suffix(".json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8"
    )

    print()
    print(f"VSA(comp) top1={top_k(vsa_ranks,1):.1%} top5={top_k(vsa_ranks,5):.1%} mrr={mrr(vsa_ranks):.3f}")
    print(f"VSA(atom) top1={top_k(atomic_ranks,1):.1%} top5={top_k(atomic_ranks,5):.1%} mrr={mrr(atomic_ranks):.3f}")
    print(f"lexical   top1={top_k(lex_ranks,1):.1%} top5={top_k(lex_ranks,5):.1%} mrr={mrr(lex_ranks):.3f}")
    print(f"random    top1={random_top1:.1%}")
    if match_sims and miss_sims:
        print(
            f"similarity gap (match - miss): "
            f"{statistics.mean(match_sims)-statistics.mean(miss_sims):+.3f}"
        )
    if swap_vsa:
        print()
        print(f"role swap (lower is better, n={len(swap_vsa)}):")
        print(f"  VSA     {statistics.mean(swap_vsa):.3f}")
        print(f"  lexical {statistics.mean(swap_lex):.3f}")
    print(f"report: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
