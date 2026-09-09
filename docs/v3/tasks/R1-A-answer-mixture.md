# R1-A — 既存M1の候補別回答を統合する

版: `r1-answer-mixture.1` / 2026-09-09

状態: **R1-A実装完了、独立読解レビュー通過。** [実測結果](R1-A-answer-mixture-result.md)。所有者の実装開始指示により実装先をOpus固定からAstra・mediumへ変更した。

レビュー方法: `plan_fast_path_audit`による本契約と既存M1 APIの読み取り照合（実装/期待値作成は担当しない）。指摘されたsupportの値別カウンタ参照、予算/数値表現内の不変性を実装・試験へ適用する。これはソース実装レビューや日本語意味の承認ではない。

R1全体の完了ではない。[R1引継ぎ](R1-connection.md)のうち、既に数式が定まっている候補間統合を最初の実装単位として取り出す。意味プログラムのコンパイラ、出典融合、言語入力は次単位。ここで注入するものは意味プログラムではなく**既存M1のFactorGraph/Query**である。

## 公開APIと許可パス

- `src/kotowake/v3/connection/__init__.py`
- `src/kotowake/v3/connection/mixture.py`
- `src/kotowake/v3/connection/demo.py`
- `tests/v3/test_r1_answer_mixture.py`
- `docs/v3/tasks/R1-A-answer-mixture.md` と `R1-A-answer-mixture-result.md`
- 入口の状態/担当同期のみ: `AGENTS.md` §20、root README/CLAUDE、`docs/v3/README.md`、`tasks.md`、`low-effort-playbook.md`、`research-plan.md`、`tasks/R1-connection.md`

既存core、v2、既存テスト、評価データ、依存宣言は編集しない。標準ライブラリだけを使う。

API:

```text
Interpretation(candidate_id: str, graph: FactorGraph, query: Query, weight: Fraction)
AnswerBatch(question_id: str, candidates: tuple[Interpretation,...], search_complete: bool)
evaluate_batch(batch, *, max_assignments: int, max_total_assignments: int) -> MixtureResult
```

IDは非空・前後空白なしのopaque文字列。候補IDの重複は禁止。tuple/型/正の整数予算を検査し、boolを整数として受理しない。入力値はfrozen dataclassと既存のimmutable core型に限定する。

`weight`は注入した絶対質量（strict Fraction、0 < w <= 1）。任意のスコアでも学習確率でもない。候補は非空、総和は1以下。`search_complete=True`なら総和は厳密に1。Falseなら、総和が1でも探索完了とは認めない。省略質量は厳密な `1-sum(w)`。floatへの変換が0になる正重みは入力で拒否する。

呼出し側が各候補を同じ質問へ対応付ける。`question_id`はその宣言であって、意味的一致の検証ではない。ValueQuery同士はsortとdomain集合の完全一致を要求し、ID/列挙順の違いは許す。TruthQuery同士は固定N/T/F/B回答空間を共有する（曖昧な参照先は異なるatomでよい）。両種の混在、異なるsort/domainは、実行前にTypeError/ValueErrorで拒否する。

## 計算

各候補で変更しないM1 `infer_exact` を呼ぶ。各候補内で正規化された `p_i(a)` に対し `mass(a)=fsum(float(w_i)*p_i(a))` を共通domain上で計算する。Value domainはSymbolId.value順、Evidence domainはN/T/F/B。生のpartitionや候補の変数数を候補重みに掛けない。

候補ごとの結果は `OK / INCONSISTENT / LIMIT / INVALID_QUERY / NUMERICAL_FAILURE`。対応するM1例外だけを捕捉し、予期しない実装例外は握り潰さない。成功はM1結果全体（Trace含む）を保存。失敗もID・元の重み・理由・試みたfactor/source IDを残す。

失敗した候補の重みと省略質量の合計を `unresolved_mass: Fraction` として返す。成功分だけで再正規化しない。したがって部分結果のmassは合計1とは限らない。

各graphのdomain積を実行前に計算する。全候補の積の総和が `max_total_assignments` を超えれば、全候補をLIMITにし、M1を一度も呼ばない。超えなければ候補別の `max_assignments` をM1へ渡す。予算を理由とした候補選択が列挙順に依存しない。

正のfeasible countなのにM1の確率が0、または正確率と正重みの積が0になる場合、その候補全体をNUMERICAL_FAILUREとして未解決へ移す。既知massの合計と成功重みの差は絶対1e-12以内を要求し、違反は例外（NumericalInferenceError）。この許容差は数値検算のみで、回答の確信閾値ではない。

## 回答経路

候補のsupportは丸めた確率の大小ではなくM1 Traceの `feasible_assignment_count > 0` から取る。

優先順:

1. 探索完了かつ全候補INCONSISTENT: `INCONSISTENT`。
2. 探索未完了、または未解決質量>0: `INCOMPLETE`。
3. supportの和集合が2値以上: `CLARIFY`。どの候補がどの値を支持するか返す。候補内の未確定と候補間の解釈差は候補別結果から区別できる。
4. supportがN一つ: `UNKNOWN`、B一つ: `CONTRADICTION`。
5. その他のsingleton: `ANSWER`。

`answer`はANSWERのときだけ値を持ち、他はNone。UNKNOWN/CONTRADICTIONはdomain/mass/Traceで状態を示す。不完全な計算でconfidence=1の回答を作らない。確認質問の自然文生成や最適化は含めない。

## 実装前に固定する試験

- 一解釈: 名前変数X=ハル、X=Yという二つの因子からY=ハル、ANSWER。
- 同名二解釈: 異なるquery variableが共にハル、重み1/2ずつでもANSWER。
- 異名二解釈: ハル/アキ、重み1/2ずつならmassは1/2ずつ、CLARIFY。
- 明示選択後: 呼出し側が選んだ候補だけを重み1で渡すと、その名前でANSWER。自動選択器は作らない。
- 既知N/Bの単点因子はUNKNOWN/CONTRADICTION。無因子の四値一様分布はCLARIFYであってUNKNOWNではない。
- 片方を不整合にした場合、残りのmassは1/2、未解決質量1/2、INCOMPLETE。両方不整合はINCONSISTENT。
- 重み1/2だけの不完全集合はmass1/2、未解決1/2、INCOMPLETE。重み1でも完了FalseならINCOMPLETE。
- 入力型/共有domain違反、queryの未登録、候補別/全体予算超過、数値underflowを検査。
- 異なる候補内domain順、候補順、factor順、ID全単射改名、無関係な自由変数追加、因子log定数加算で答えのmass/経路は不変（数値は絶対1e-12）。
- 直接列挙の独立参照式で有限tableの複数組を照合。参照計算はM1/mixtureの内部helperを呼ばない。日本語の意味レビューではない。

CLIは `python -m kotowake.v3.connection.demo`。stdoutへJSON、ファイル保存なし。固定graph例であり、日本語入力を理解したデモとは表示しない。結果には全候補の根拠ID・未解決質量を含む。

対象テスト→公式WSL2全体テスト→diff/許可パス確認を行う。R1-A結果だけを報告し、R1全体や日本語理解の完了としない。
