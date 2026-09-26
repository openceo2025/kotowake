# KOTOWAKE 研究タスク

更新: 2026-09-27 / 正本: [研究計画](research-plan.md)

旧M2→M3→M4→M5の直列工程は、新研究の入口条件として廃止した。旧成果の受理状態は変更しない。新工程はR1〜R5。

## 現在のボード

| 工程 | 状態 | 次の具体的作業 | 完了条件 |
|---|---|---|---|
| 計画の切替 | 文書整備済み | 研究計画と入口文書を使う | 古い工程順と区別できる |
| R1 接続実験 | [限定接続完了](tasks/R1-B-semantic-compiler-result.md) | R3から再利用 | 注入意味から回答までC1〜C8と独立参照に一致 |
| R2 対照データ | [統制pilot整備完了](tasks/R2-contrastive-data-result.md) | 64族の封印済み比較SPECをR3へ渡す | 識別可能/不能を区別、越境0、独立確認 |
| R3 学習比較 | 初回HOLD。R3-E文書復元FAIL、R3-F run-1は実装エラーで仮説未測定。R3-G/Hは構造化oracle診断まで完了 | Fは別IDの技術的再測定を独立レビュー後に一度だけ実行。G/Hの結果を保全 | G/Hの構造化oracle経路が基準参照に一致。どちらも日本語学習の証拠ではない |
| R4 計算拡張 | 計算量が障害になった場合のみ | 変数消去など最も効く一手を選ぶ | 小問題の基準器一致と規模/速度の改善 |
| R5 ローカル対話 | 学習経路の確認後 | 事実入力・質問・明示訂正を薄いUIでつなぐ | 固定例以外の新規対話を独立試験 |

R1の小さな表示デモは早期に出すが、自由な日本語理解とは呼ばない。R4の実装をR3の前提にしない。

## 次担当への作業単位

### R3-F: 固定run-1失敗。実験結果は未測定

- 所有者の継続目標に基づき、同じ狭い科学的契約を新IDで一度だけ再測定する[R3-F v3 preregistration](tasks/R3-F-v3-preregistered-remeasurement.md)を固定した。別実験の`corpus-2`は224/224/1792介入、R2文書40/8、manifest SHA `3a7015fb39a1ef1c6ceb67ee4b7c8d1cab2b1bf1a8ab9e8f41e469805364b0cc`。run-1/corpus-1は変更していない。
- v3は欠落していた2つのworld importを既存R3-E実装へ接続し、両文書helperを実行する回帰テストを追加。対象40件と公式WSL2全体2471件（2 warnings）が通過。次は独立コード/契約/corpusレビューとreview-v3.jsonの作成。レビュー承認前にGPU実験を開始しない。

- R3-Eの独立結果照合は完了。各seedで単文train/dev224/224、R2文書0/48。誤りはName/Owns種別。
- R3-E実装/報告は `c4e9a71` に記録済み。生成run/checkpointはローカルgitignore領域に保持し、旧runは再試行しない。
- [R3-Fカード](tasks/R3-F-opaque-identifiers.md)に入力変換、改名介入、同条件学習、SHA、予算、gate、許可パスを固定。データ生成と実装を完了し、独立コード/実行前レビューで承認。対象58件・全体2434件のテスト通過。
- 固定run-1は6 checkpointを保存後、RAW seed 0の文書復元で欠落module importにより停止。部分予測と失敗証跡は保持し、再実行しない。詳細は[R3-F結果](tasks/R3-F-opaque-identifiers-result.md)。精度・比較・文書復元・gate・仮説の成否は未測定。
- R3-Fを根拠にする自然文end-to-end主張は保留。所有者が以前承認したR3-G/Hは、カード§7の範囲に限り入力を独立封印した構造化/oracle診断として設計・実行可能。R3-F成功の代用にはしない。
- [R3-G設計](tasks/R3-G-structured-query-oracle.md)と[R3-H設計](tasks/R3-H-oracle-route-comparison.md)は独立設計レビュー済み。Gはtrain/dev_tuneの構造化入力だけで質問到達先→R1を照合し、2026-09-27のrun-1で両split合計576/576 PASS。候補数はtrain `{1:216, 2:209, 3:49, 4:6}`、dev_tune `{1:44, 2:34, 3:18}`。
- H停止条件は独立適用済み: singletonのみの条件は不成立（複数候補316/576）。既存同等三経路照合も独立コード監査で未発見。HはGの封印bundle上でWORLD_REFERENCE・一つのjoint factor・R1候補混合を比較する。
- R3-H実装は専用18テストと公式WSL2全体2467テスト（2 third-party warnings）に合格し、独立事前実装レビューも承認。run-1を一度測定し、保存予測/結果の独立監査も承認済み。train 480/480、dev_tune 96/96、incomplete 0。結果は[tasks/R3-H-oracle-route-comparison-result.md](tasks/R3-H-oracle-route-comparison-result.md)。
- G/Hは自然文を読まず、学習もしない。どちらも日本語入力能力・一般化・学習優位の証拠ではない。
- Fの欠落importは実装欠陥で、仮説の支持/棄却を示さない。R3-F run-1を再試行せず、checkpoint・部分予測・失敗証跡は変更しない。
- R3-G/Hの契約は独立設計レビュー済み。Gでは予測保存前にgoldを読まず、caller-pinned bundle manifestで全入力を認証した。Gのbundle/コード独立実装レビュー後にのみ推論し、そのrunは全件PASS。
- R3-G corpus-1 bundle/実装は2026-09-27に独立レビュー済みでcaller-pinned。manifest `a2502c7c32fd15fc084d4102c81c1051dbb8b35b3e345c02beef5fd9c443e799`。run-1は全576件PASS。予測SHA `d915054af4bd99f31d34eccdebbd3ec85ad4fda3c2ed3884188b23080f2efb2a`。
- R3-Hはcandidate mixture対joint-factor周辺化の数理診断に限定。停止条件は不成立で、実装/結果とも独立監査済み。run-1の三経路は576/576で一致した。
- G/Hを通過しても学習または日本語理解が成立したとは扱わない。次の日本語入力学習診断は、G/Hの限界を踏まえて別途設計・封印する。
- 旧案の単一/直接/混合という学習方式比較はR3-learningで既に実施・HOLD。今回のR3-Hは別の数理oracle比較であり、R4/R5は未実行。局所パーサーの失敗を論理コアの仮説棄却と混同しない。

### R1: 意味コンパイラまで接続済み

- R1-Aの候補別回答統合へ、独立レビュー済み[R1-B](tasks/R1-B-semantic-compiler.md)の意味コンパイラを接続した。旧部品は変更していない。
- 有限属性・等値・ground観測を単一joint因子へ変換し、別方式の参照計算と比較した。最終テスト数は上記結果文書を参照。
- 必須の区別: 二匹とも同名なら回答、名前が異なるなら確認、N/B/不整合/探索未完了は別。
- 自然日本語解析・学習・一般的な所有検索は未実装。R1を日本語性能の証明としない。
- 作らないもの: 新しい巨大文法、日本語辞書拡張、TPR、NN学習、新UI基盤。

### R2: 統制pilotを封印済み

- [契約](tasks/R2-contrastive-data.md)・[結果と信頼するSHA](tasks/R2-contrastive-data-result.md)。正本は`data/v3/r2/v2/`。
- train/dev_tune/dev_evalは480/96/192行、40/8/16独立世界族。構造族の越境0、独立表層検査768行エラー0。
- 限定文型のpilot。全候補goldの無信号ではないが、学習成功・一般日本語・1%安全性の証明ではない。
- R3でもmanifestのencoder/3seed/予算/校正/比較仕様を保持した。gold worldやproposal inventoryを評価入力へ渡さない。
- R3の採用基準は[研究計画 §7](research-plan.md#7-成功保留撤退の判断)に従いHOLD。単一/統合は全保留で、学習優位は確認できなかった。結果を保存し、同じ実験の追加訓練はしない。

## 今は行わないこと

- M2/M3を一括受理する、または旧M3-D用に任意の好みラベルを増やす。
- 旧frozen/blind/internalの開封、既存goldの分析による新データ作成。
- 失敗した実験の期待値だけを直して成功とする。
- 全面リライト、不要な物理削除、製品既定の変更、公開。
- 数学の実装判断を低effort担当へ丸投げする。

## 旧成果への索引

旧計画の完了作業を再開するためではなく、再利用部品の根拠と限界を確認するために読む。

- [M0結果](tasks/V3-M0-result.md)
- [M1結果](tasks/V3-M1-result.md)
- [M2カード](tasks/V3-M2.md)
- [M3-B結果](tasks/V3-M3B-result.md)
- [M3-C結果](tasks/V3-M3C-result.md)
- [M3-D結果](tasks/V3-M3D-result.md)

一つの実装単位につき、契約・実測報告・必要なレビュー記録を残す。仕様テスト、言語の意味レビュー、学習性能、製品採用を別々に報告する。
