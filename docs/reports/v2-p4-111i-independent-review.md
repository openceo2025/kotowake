# P4-111I: surface probe independent semantic review

実施日: 2026-08-14
状態: **DONE (independent mechanical review)**

P4-111Hの9件について、期待JIRを派生処理へ渡さず、別実装の表層認識器で入力文から
述語・役割・真理値を再構成した。

```text
cases       9
matched     9
errors      0
status      independently_reviewed
```

レビュー実装は[`surface_review.py`](../../src/kotowake/v2/fld/surface_review.py)、
証跡は[`v2-p4-111i-independent-review.json`](v2-p4-111i-independent-review.json)。

これは9件の明示probeに対する独立機械レビューであり、一般日本語の意味理解や製品精度を
示さない。probeは引き続き診断用であり、train/dev_eval/frozen/internal/blindへ昇格していない。
