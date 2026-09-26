# R3-H — 候補混合と同時因子の回答周辺化比較

版: `r3h-oracle-routes.2` / 設計日: 2026-09-27
状態: **PASS_ONE_SHOT / INDEPENDENT_RESULT_AUDIT_APPROVED**

R3-F v2 run-1は実装エラーで測定不成立だったが、別IDのv3 run-2は既知の合成文型に対する限定local-reader gateを通過した。R3-G/HはFの結果を拡張・代替しない、自然文入力を使わない構造化/oracle診断である。R3-Gの封印bundleと実装を入力とし、別の新run artifactへ結果を保存する。

R3-G封印後の停止条件監査（2026-09-27）: 全候補がsingletonではない（train 264/480、dev_tune 52/96、計316/576が複数候補）。R1/core/R3Bの既存テストにも、同一R2 oracle行・同じ許容参照先でWORLD_REFERENCE、一つの全候補joint factor、R1候補混合を三者比較する照合は見つからず、Hは不要条件に該当しない。別レビュー担当による設計/コード監査で確認。

独立事前実装レビュー: **APPROVED**（2026-09-27）。R3-Gのcaller-pinned manifest/input/prediction/result、全576行のID/split順、予測hash、候補数、singleton停止条件を確認。R3-G scorer gold/R2/dev_eval/R3-F/保護評価は開かず、H実験は実行していない。専用18テストと公式WSL2全体2467テスト（2 third-party warnings）が通過。

一回限りのrun-1は2026-09-27にPASSし、独立結果監査もAPPROVED。全576行（train 480、dev_tune 96）を保存済み予測から照合し、identity/hash/split/集計/trace gateに不一致なし。train 480/480、dev_tune 96/96、未完了0。詳細は[R3-H結果報告](R3-H-oracle-route-comparison-result.md)。

## 1. 問いと範囲

同じ構造化世界・質問・許容参照先について、**候補ごとに正規化して回答を混ぜるR1経路**が、**参照先を潜在変数とする一つの同時因子を周辺化する経路**および独立参照と同じ名前分布を返すかを確認する。これはR1-Aで未比較の二つの有限計算経路の一致を調べるため、単に既存C2/C3を大量再実行するのとは異なる。

学習・校正・推論重み推定はしない。候補重みはR2の実験規約どおり許容参照先間の一様事前で、自然言語から得た確率ではない。R2 dev_eval、R3-F artifacts/checkpoint、旧frozen/internal/blindは読まない。R3-Gの独立レビュー済みmanifest digestとinput SHAが認証できなければHを実行しない。

## 2. 比較する三計算経路

1. **WORLD_REFERENCE**: R1とは独立な `research_data.world_reference.evaluate_world` の名前分布。
2. **JOINT_FACTOR**: R3-Gの許容参照先だけをentity variable domainにし、各refへ等しい重みを置き、world内のnameへ確率1で写す単一の有限TableFactorを作ってM1でname variableを周辺化する。scopeは`(ref,name)`、許可セルは到達可能な各`(ref,対応name)`だけ、log-potentialは0/-inf。正規化後はR2の一様な許容参照先事前をnameへ押し出した分布になる。
3. **R1_CANDIDATE_MIXTURE**: R3-Gと同じ全候補を同じ `Fraction(1,n)` でR1 `evaluate_program_batch` へ渡す。成功候補の再正規化、候補間の重み変更は禁止。

JOINT_FACTORはH内でR1 compiler/mixtureのhelperを呼ばずに組み立てる。WORLD_REFERENCEはR1を呼ばない。これにより「独立な集合参照」「単一M1 joint-table marginal」「候補別M1正規化後のR1混合」を照合する。いずれかの計算が予算・数値上限を越えたら、その行は不一致ではなく未完了として残す。

## 3. 固定指標

train/dev_tune別に全行を報告:

- 三経路の名前分布、route、clarification要否
- JOINT_FACTOR対WORLD_REFERENCE、およびR1_CANDIDATE_MIXTURE対双方の最大絶対分布差と一致行数
- probability差は各nameで絶対`1e-12`以内を一致とする（R1-A/Bの数値許容差）。ref集合/support/routeは厳密一致。
- 各計算のfeasible count、partition、M1 trace、未解決/未完了数
- `同名複数参照先`でのANSWERと`異名複数参照先`でのCLARIFY一致数
- split別件数、run/input/code hash、各経路の計算時間/最大表サイズ

比率の有意差・学習優位・一般性能推定はしない。48 family由来の反復行を独立標本として扱わない。

## 4. 受入と判断

JOINT_FACTORとR1_CANDIDATE_MIXTUREは全行でWORLD_REFERENCEおよびR2 goldの参照先/name/support/routeに厳密一致し、各nameの確率差が`1e-12`以内、未完了0、未解決mass=0であること。許容参照先が複数でも名前が一種類ならANSWER、複数nameならCLARIFYとなること。

この条件を満たしても「解釈統合が学習器より有利」とは結論しない。oracle候補と正解を直接注入したときに、候補ごとの正規化混合が潜在参照先を含む同時因子の周辺化と一致するかだけを結論する。事前の停止条件は、(a) R3-Gの全候補がsingleton、または (b) 独立レビューでR1に同一構成のjoint-factor-vs-mixture全行照合が既にあると確認された場合。このいずれかならrunを作らず「H不要」と記録する。

## 5. 実行境界

R3-Gの検証済み予測と同一候補だけを使い、三計算経路の予測を終えてSHAを保存するまでscorer-only goldを開かない。R3-Gと同一のR2 manifest SHA・caller-pinned input bundle SHAを参照する。H固有のsummary/run artifactは`data/v3/r3h/run-1/`へ新規作成し、上書きしない。

許可する新規範囲: `src/kotowake/v3/r3h/`, `scripts/r3h_*.py`, `tests/v3/test_r3h_*.py`, `data/v3/r3h/`, 本カード/結果報告、および`docs/v3/tasks.md`・`docs/v3/README.md`の状態同期。

R1/core/R2/v2/R3-F/Gのコード・artifact・旧評価データ・依存は変更しない。対象テスト、公式WSL2全体テスト、`git diff --check`、独立レビュー後に限定コミットする。
