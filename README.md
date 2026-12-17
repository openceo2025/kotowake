# KOTOWAKE（ことわけ）

**Japanese Logic IR Engine — 日本語命題抽出・論理推論エンジン**

自然日本語を人間可読な論理中間表現（JIR）へ分節し、古典的な記号論理エンジンで
推論・矛盾検出・不足前提発見を行い、証明列に接地した日本語の答えを返すシステム。

```text
自然日本語
→ JIR / AST 候補
→ validator / normalizer
→ 論理エンジン
→ 証明列/矛盾/不足前提/結論
→ Trace-grounded Japanese answer
```

- 要求仕様・プロジェクト思想: [AGENTS.md](AGENTS.md)
- 設計思想・実装方針: [CLAUDE.md](CLAUDE.md)
- 現行の研究計画: [docs/v3/research-plan.md](docs/v3/research-plan.md)
- V3開発の入口: [docs/v3/README.md](docs/v3/README.md)
- V3数理契約: [docs/v3/mathematical-core.md](docs/v3/mathematical-core.md)
- V3実装タスク: [docs/v3/tasks.md](docs/v3/tasks.md)
- v2 アーキテクチャ: [docs/architecture-v2.md](docs/architecture-v2.md)
- v2 Phase 3 総括: [docs/phase3-summary-v2.md](docs/phase3-summary-v2.md)
- Git運用: [docs/git-workflow.md](docs/git-workflow.md)
- JIRテキスト形式の文法: [docs/jir-format.md](docs/jir-format.md)

## ライセンスと公開版について

- コードと文書は [MIT License](LICENSE)。
- 一部の実験は日本語形式論理演繹ベンチマーク JFLD（Hitachi, Ltd. の `hitachi-nlp/JFLD`、CC BY 4.0）を使う。
  データは同梱せず、各自で取得する（[docs/limited-domain-benchmark.md](docs/limited-domain-benchmark.md)）。
  文書中の短い例文には JFLD の validation の文を含む。
- 公開リポジトリでは、未見のまま保つ必要がある評価用データ（ブラインド評価・内部テスト・holdout・凍結評価・`data/` 以下の生成物）を
  履歴ごと除いている。それらを読むテストは、ファイルが無いときは理由を示してスキップする（`tests/conftest.py`）。それらを作る・読むスクリプトは公開版では動かない。

## 現在の二つの系統

```text
v2: 既存の rule_only ローカルチャットと評価履歴。比較基準として保持する。
V3: 型付き意味グラフ + 四値確率因子グラフを、新しい名前空間で段階実装する。
```

新研究は「学習した意味の部品を組み合わせ、未知の問いへ答えられるか」を
検証する。旧M2→M3→M4→M5の直列工程は主線から外した。
[R1](docs/v3/tasks/R1-B-semantic-compiler-result.md)は、意味候補→因子→回答統合の
限定接続を完了し、[R2](docs/v3/tasks/R2-contrastive-data-result.md)の統制pilot用
768行・64世界族と比較仕様を封印した。次はR3の学習比較。自由な日本語解析や
言語学習は未実施で、製品既定は変更していない。

## v2 方針

KOTOWAKE は、自然言語QAを直接学習するモデルではない。
NNは日本語と JIR/AST/Trace の境界変換を担当し、推論は非学習の論理層が行う。

旧 M5 の `自然文 → JIR文字列` seq2seq は experimental baseline として扱う。
今後の成功指標は token loss ではなく、ASTスロット一致、論理実行結果一致、
Trace忠実性、回答の接地性で判断する。

## v2比較系の状態（旧マイルストーン）

マイルストーン M1/M2 と、保守的な M3 コアまで実装済み
（jir/logic/dialogue の推論コアは標準ライブラリのみで動作）:

- 7値真理値（真/偽/推定真/推定偽/不明/保留/矛盾）と否定・併合演算
- 役割付き引数 + 様相（可能/義務/禁止）を持つアトム
- 前向き連鎖推論エンジン: 規則/例外/明示的優先による衝突解決、矛盾検出、証明列
- 不足前提発見（答えが出ないとき、何が不明かを質問として返す）
- JIRテキスト形式のパーサ / バリデータ / 日本語レンダラ
- ターン横断の対話状態
- 規則ベース自然文 → JIR 変換の最小プロトタイプ（AGENTS.md §17 Case1〜4）
- M3: Datalog 変数を含む規則、変数安全性検証、明示的な偽条件の前向き連鎖

M4 の合成データ生成と旧 M5 の小型モデル学習コードは実験的な足場。
以下は旧v2パイプラインの実装履歴であり、新研究の着手順ではない。
Phase 3 では、L0-L6 の 200件 golden、評価レポート、候補 ranker、
Trace verbalizer baseline、自然入力 E2E CLI、QA-to-Trace 実例まで整備した。

## 使い方

テストはWSL2側のLinux用仮想環境で実行する。Windows側の `python` や `pip` からは実行しない。

PowerShell / Codexから:

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\test-all-wsl.ps1
```

WSL2ターミナルから:

```bash
bash ./scripts/test-all-wsl.sh
```

```python
from kotowake.dialogue.manager import DialogueManager

m = DialogueManager()
print(m.process("""
規則 R1: もし 仕様変更()=偽 ならば 納期短縮(可能)=真
例外 R2: もし 遅延(対象=部品納入)=真 ならば 納期短縮(可能)=偽
事実 F1: 仕様変更() = 偽
事実 F2: 遅延(対象=部品納入) = 真
質問 Q1: 納期短縮(可能) = ?
"""))
```

```text
Q1 への回答:
結論:
  納期短縮(可能) = 偽

根拠:
  1. 事実 F1: 仕様変更() = 偽
  2. 事実 F2: 遅延(対象=部品納入) = 真
  3. 規則 R1 発火: 仕様変更() = 偽 により 納期短縮(可能) = 真
  4. 例外 R2 発火: 遅延(対象=部品納入) = 真 により 納期短縮(可能) = 偽
  5. 衝突解決: 納期短縮(可能) について R2 が R1 に優先（例外規則の優先） → 偽
```

## ローカルチャットUI（製品試作）

自然文を入力して、KOTOWAKEの回答・JIR候補・Traceをブラウザで確認できます。
外部APIは使わず、推論は既存の`Conversation`→JIR→論理エンジン→Trace経路だけを
通ります。データはメモリ上のローカルセッションにのみ保持されます。

PowerShellからWSL2の正式環境で起動します。

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\run-chat.ps1
```

ブラウザで <http://127.0.0.1:8765/> を開いてください。終了はサーバーの端末で
`Ctrl+C`です。ポートを変える場合は次のようにします。

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\run-chat.ps1 -Port 8770
```

この画面は入力境界を確認するためのローカル製品試作です。一般日本語の精度や
本番公開を意味せず、回答が`不明`になった場合は推測で補完していません。重要な
判断では、画面の「JIR候補」と「Trace（根拠）」を確認してください。
