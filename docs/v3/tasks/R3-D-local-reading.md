# R3-D — 質問を読む学習の成立確認

契約 `r3d-local-reading.1`。起点 `6990cc6`。所有者が2026-09-15に実行を承認。
R3-Cの固定encoder/線形head診断とは別の、ランダム初期化・全encoder学習。
限定された明示回数の読み取りであり、推論・一般日本語・回答安全性の検証ではない。

## データ

認証済みR2 v2のtrain/dev_tuneのみ。既存R3認証で旧source/checkpointの不変も照合。
`variant=depth, query.hops=3, query.focus=None` を選び、元行17/5・族17/5を要求。
各世界・anchor・描画条件を保持し、既存renderを読み取り専用で使用して0/1/2/3回の4文を生成。
元文との唯一の差は `ちょうど3回` の数字。全深さで到達集合が非空であることを確認。
派生68/20行は元row/family/splitを継承し、四文組の越境を禁止。新規holdoutとは呼ばない。
語彙・構造のsplit差は残り、独立世界数は17/5。既存データを書き換えない。

## 比較

G/Qとも同じ全文を入力。Gは全本文byte、Qは一意な行頭「起点は」から末尾までの本文byteの表現を平均。
PAD/BOS/EOSは平均に含めない。質問の数字抽出は禁止。境界欠落/重複、2048token超過は拒否し切り詰めない。
意味入力境界はtextだけを受け、forwardへはtext由来のtoken/maskだけを渡す。world/query/正解を渡さない。
UTF-8 byte vocabulary259、PAD256/BOS257/EOS258、幅128、学習可能な2048位置embedding、
Transformer2層/4heads/FF256、ReLU・postnorm（PyTorch標準）、dropout0、線形4分類。
G/Qで変わるのは読み出しmaskだけ。全パラメータ学習、回数CEのみ。

seed0/1/2。各seedの初期stateを両armへ同一コピー。バッチ順も同一。
各stepはソート済み17族からPython Random(10000+seed)で異なる2族をsampleし、各族の0/1/2/3の8行。
AdamW lr=.001, betas=(.9,.999), eps=1e-8, weight_decay=.01、global gradient norm clip1。
float32、TF32無効、threads4。各arm固定2000更新、スケジュール/早期終了/最良checkpoint選択なし。
train曲線は0/100/250/500/1000/2000。最終train予測は2000時の値を保存。
全6モデル保存後にdev_tuneを一度だけ予測・採点する。温度/閾値調整はしない。

## 資源・失敗

各学習300秒（初期train測定・途中測定・checkpoint保存を含む）、6学習合計1800秒。
ホストRAM/VRAM各8GiB。測定中も資源上限を検査。超過、OOM、非有限loss/logit/勾配は記録して停止。
GPU退避、バッチ変更、予算延長、自動再試行禁止。既存runがあれば再開せず拒否。
実装不具合による停止も失敗証跡を残し、測定後改訂として扱う。

## 指標・解釈

正解数、4x4混同行列、各クラスrecall、macro recall、四文全正解の族数、NLL、全行logits/確率/予測、
train曲線、初期/最終state・encoder変更、バッチ順hash、source/data/checkpoint SHA、時間/RAM/VRAMを記録。
学習成立はarm別に全3seedのtrain68/68正解。開発20行は別報告。
両arm成立: この小課題は学習可能。Qのみ: 当条件で質問読み出しが有効。Gのみ: Q優位を支持しない。
両方未成立: 予算内の学習不成立。情報破壊やコアの不可能性とは結論しない。
成功しても回答経路へ統合せず、失敗しても自動拡大しない。

## 境界と完了

許可: 新規src/kotowake/v3/r3d/、scripts/r3d_*.py、tests/v3/test_r3d_*.py、data/v3/r3d/、
本契約とR3-D-local-reading-result.md、README/tasksの状態同期。
既存R1/R2/R3/R3-B/R3-Cのsource/results、v2、閾値、旧評価、.claude/は不変。
外部コーパス/モデル/API取得、dev_eval/frozen/internal/blind、UI・出荷変更は禁止。
契約・教材・コードの独立レビューを実行前に行う。対象/公式WSL全テスト、結果独立照合、差分確認、
実測報告と限定コミットで停止。実験完了と仮説成功は別に記録。

## 設計レビュー

独立担当r3d_design_reviewは17+5族の対照四文方式を妥当と確認。
95%/17件は実質100%であるため、所有者への事前方針で明示した68/68を基準とした。
独立した新評価とは呼ばず、質問読み出しの優位を情報破壊の証明と呼ばない。
教材・コード実物のレビュー（2026-09-15）: r3d_design_reviewが学習開始可と判定。
生成器を再利用しない独立照合で全88行の元SHA/役割、17/5族、68/20行、元行対応、
回数一か所だけの変更、独自の0〜3段到達計算、質問境界、族/正規化入力の越境0を確認。
最大入力1666token。同一初期値/バッチ、全encoder学習、固定予算、6checkpoint保存後の開発測定を
コード上で確認。追加した停止・上書き拒否テストを含む対象14テストがWSLで合格。
これは実行前レビューであり、学習性能の受理ではない。
