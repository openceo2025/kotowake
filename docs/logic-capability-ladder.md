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
- 関数項生成、無限領域推論は未対応。

Verification:

```bash
python3 -m pytest tests/test_logic_engine.py tests/test_jir_parser.py
```

## L4: Quantifiers And Focus Operators

Status: implemented

- JIR `量化` 文で `存在` / `全称` を扱う。
- 変数を含む通常 `質問` は存在質問として評価する。
- 範囲は有限のドメイン事実（例: `人(主体=太郎)=真`）から作る。
- `限定` の `only` / `のみ` / `だけ` / `しか` を排他的限定として扱う。
- `も` / `こそ` は焦点付き事実として AST に保持する。排他導出はしない。
- AST / JSONL / evaluator / pipeline が量化・限定を保持する。

JIR examples:

```text
量化 Q1: 存在 ?X in 人: 提出する(主体=?X) = 真
量化 Q2: 全称 ?X in 人: 提出する(主体=?X) = 真
限定 F1: 入室する(主体=太郎) = 真 only 主体 in 人
```

Verification:

```bash
python3 -m pytest tests/test_logic_engine.py tests/test_jir_parser.py tests/test_v2_pipeline.py
```

## L5: Stratified Negation And Closed Scopes

Status: implemented

- 条件に `未証明 <リテラル>` を書ける。これは negation-as-failure であり、
  明示的な `偽` 条件とは区別する。
- NAF 条件の変数は通常条件で束縛済みでなければならない。
- `閉世界` 宣言で、有限範囲内の未証明命題を `偽` として導く。
- 閉世界宣言がない命題は未証明でも `不明` のまま保持する。
- `不明` の主張、明示的 `偽`、未証明による `偽` は Trace 上で区別できる。

JIR example:

```text
事実 D1: 人(主体=太郎)
事実 D2: 人(主体=花子)
事実 F1: 提出する(主体=太郎)
閉世界 C1: 提出する(主体=?X) in 人
質問 Q1: 提出する(主体=花子) = ?
```

Current semantic boundary:

- NAF 規則は、正の規則を飽和させた後に単回評価し、その後に正の規則を再飽和する。
- 一般の再帰的 negation-as-failure や無限領域の閉世界推論は対象外。
- 制約ソルバを必要とする数値・時刻・集合制約は L6 に送る。

Verification:

```bash
python3 -m pytest tests/test_logic_engine.py tests/test_jir_parser.py tests/test_v2_pipeline.py
```

## L6: Constraint And Solver Integration

Status: implemented

- 数値制約、日付制約、集合制約を専用 evaluator に渡す。
- 制約は通常の JIR アトムとして質問または規則条件に書く。
- 制約 evaluator は基礎化済みアトムだけを評価する。
- 変数を含む制約条件は、通常条件で束縛された後に評価される。
- Trace に `制約評価` として solver 名、入力、出力、理由を残す。
- 制約 predicate は typed registry で kind/value type/roles を管理する。
- 制約条件が `不明` のため規則が発火しない場合、その制約を不足前提とし、
  query trace に solver diagnostic を残す。
- 論理エンジン側は solver 結果を opaque な自然文で受け取らない。

JIR examples:

```text
質問 Q1: 以下(左=80, 右=100) = ?

事実 F1: 価格(対象=商品A, 値=80)
事実 F2: 予算(対象=商品A, 値=100)
規則 R1:
  もし 価格(対象=?X, 値=?P)=真
  かつ 予算(対象=?X, 値=?B)=真
  かつ 以下(左=?P, 右=?B)=真
  ならば 購入可能(対象=?X)=真
```

Supported first-slice predicates:

```text
数値/日付:
  以上 / 以下 / 超過 / 未満 / より大きい / より小さい
  以前 / 以後 / 前 / 後 / 同日
  日数以内 / 期間以内

集合:
  含む / 含まれる / 部分集合 / 交差あり
  重複なし / 少なくとも / 高々 / ちょうど

等価:
  同一 / 等しい / 異なる
```

Current semantic boundary:

- 外部 Z3 などはまだ必須依存にしない。初期 L6 は標準ライブラリの専用 evaluator。
- 数値は単純な十進数、全角数字、カンマ、`円/千円/万円` の正規化を扱う。
- 日付は `YYYY-MM-DD`, `YYYY/MM/DD`, `YYYY年M月D日` と全角数字を扱う。
- 集合値は `太郎|花子|次郎` のように `|` 区切りで書く。
- 制約は値を検査するだけで、新しい変数束縛や探索空間生成はしない。

Verification:

```bash
python3 -m pytest tests/test_logic_constraints.py tests/test_v2_pipeline.py
```
