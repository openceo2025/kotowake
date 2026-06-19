# Logic Capability Ladder

KOTOWAKE の論理層は、NN のスケールアップではなく、検証可能な能力単位で進める。
各レベルは単体テスト、JIR 入力例、Trace 出力で確認できることを完了条件にする。

## L0: Ground Facts And Queries

Status: implemented

- 変数を含まない基礎アトムを登録する。
- 事実の真理値 `真`, `偽`, `推定真`, `推定偽`, `不明` を保持する。
- 質問に対して現在状態の値を返す。

Verification:

```bash
python3 -m pytest tests/test_jir_parser.py tests/test_truth_values.py
```

## L1: Ground Rules And Trace

Status: implemented

- `もし A ならば B` の前向き連鎖を行う。
- 条件が推定値で満たされた場合、結論を推定値へ弱める。
- 導出に使った事実・規則を Trace として残す。
- 不明なゴールに対して不足前提を返す。

Verification:

```bash
python3 -m pytest tests/test_logic_engine.py
```

## L2: Exceptions, Priority, And Conflicts

Status: implemented

- 通常規則と例外規則を区別する。
- 明示的優先宣言 `優先: R2 > R1` を扱う。
- 事実、例外、確定値、推定値の優先順位で衝突を解決する。
- 解決不能な相反は `矛盾` または `保留` として扱う。

Verification:

```bash
python3 -m pytest tests/test_logic_engine.py tests/test_v2_pipeline.py
```

## L3: Datalog-Style Variables

Status: implemented

- JIR の引数値 `?X` を規則内の変数として扱う。
- 事実に変数を含めることは禁止する。
- 規則結論の変数は条件側で束縛されている必要がある。
- 変数条件を基礎アトムに単一化し、全マッチに対して規則を発火する。
- 複数条件で共有される変数を join する。
- 派生事実を使った連鎖導出を行う。

Current semantic boundary:

- 否定条件は negation-as-failure ではない。状態内に明示的な `偽` または `推定偽` がある場合だけ満たされる。
- 変数規則は、現時点では有限の基礎事実集合に対する前向き飽和として扱う。
- 層化否定、存在量化、関数項生成、無限領域推論は未対応。

Verification:

```bash
python3 -m pytest tests/test_logic_engine.py tests/test_jir_parser.py
```

## L4: Quantifiers And Focus Operators

Status: planned

- `すべて`, `誰か`, `誰も`, `一部` を量化として扱う。
- `だけ`, `しか`, `のみ`, `こそ`, `も` を焦点・限定・排他条件として扱う。
- `ONLY_IF`, `FOR_ALL`, `EXISTS` を JIR/AST に明示する。

## L5: Stratified Negation And Closed Scopes

Status: planned

- negation-as-failure を使える範囲を明示する。
- 閉世界として扱えるスコープと、不明を保持すべきスコープを分ける。
- `Aではない`, `Aとは限らない`, `Aではないとは限らない` を混同しない。

## L6: Constraint And Solver Integration

Status: planned

- 数値制約、時刻制約、集合制約を外部 solver または専用 evaluator に渡す。
- Trace に solver 入出力と根拠を残す。
- 論理エンジン側は solver 結果を opaque な自然文で受け取らない。
