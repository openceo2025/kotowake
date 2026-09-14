# R3-C — 凍結表現から質問の深さを学び直す小規模診断

版 `r3c-depth-probe.1`。実装前契約。R3-B独立レビューの重大欠陥が解決してから実行。独立担当 `r3b_independent_review` は契約開始可と判定。

## 問い

既存encoderの全文平均表現から0/1/2/3段を区別できるか。多数派1段への偏りに、目的関数のクラス不均衡補正が寄与するか。
これは深さ分類だけのtrain-fit診断。日本語一般・深い論理推論・回答能力の改善を主張しない。

## 固定比較

- 既存R3の3checkpoint、encoderと全ての既存headは不変。
- 既存text-only forwardでhops線形層へ渡される128次元表現をhookで取得。goldは特徴生成に渡さない。
- 別の4出力線形層だけを、元のhops重みからコピーして学習。
- U: 全480行の通常cross entropy平均。
- W: 各クラス内cross entropy平均の4クラス等重み平均。
- 両armともfull-batch480行、Adam lr=0.01、既定betas/eps、weight decay=0、500更新、CPU float32。dropoutなし。最後の重みを使用し、途中の最良値選択・再試行・探索なし。
- 同一seedでは同じ初期重み・特徴を使用。違いは損失のクラス重みだけ。元モデルは一切更新しない。
- encoder特徴生成は元R3同様TF32無効・threads4・1行30秒/VRAM8GiB以内。失敗行があれば集合を減らさず停止。
- 線形学習は各seed/arm60秒以内、全runホストRAM8GiB以内。超過・非有限値は停止して記録。checkpoint変更禁止。

## データ・測定

R2 v2のtrain480行/40族のみで学習。dev_tune96行/8族は最後の診断測定のみ。dev_eval・旧frozen/internal/blindは読まない。R3/R3-Bの認証を再利用し、checkpoint/manifest/既存sourceをGPU前に照合。
0/1/2/3段のtrain件数40/400/23/17を確認。語彙・世界構造・variantと深さの交絡は解消していない。

元head/U/Wについて、train/dev_tuneの4×4混同行列、各クラスrecall、macro recall、全体accuracy、NLL、予測クラス数を記録。
主比較は同一seedのW−U macro recall。3seedを独立データとして有意差検定しない。
U/Wのarm別に、trainで各クラスrecall90%以上を全seedで達成した場合だけ「この特徴・予算で4深さを学習できた」と記載。それ以外は到達値を報告し、表現に情報がないとは断定しない。dev_tuneでの値は開発内診断で、正式held-out性能ではない。特徴抽出時には元head再計算のargmaxとtext-only forwardのargmax一致を全行確認する。
成功でも回答経路へ統合しない。Bの名前分布保持は今後の候補として維持するが、この診断には回答計算を混ぜない。

## 境界・完了

許可: 新規 `src/kotowake/v3/r3c/`、`scripts/r3c_*.py`、`tests/v3/test_r3c_*.py`、`data/v3/r3c/`、本契約/結果、既存入口状態。
R3-Bのレビュー記録は新規文書に残し、封印済みR3-B契約/source/resultsを編集しない。
出力は新規runのみ。ソース/データ/特徴/学習後headのSHA、実行時間・RAM/VRAM、途中loss、全行予測を保存。初期・終了の元モデル重み一致を確認。
契約とコード/結果の独立レビュー、対象テスト・公式WSL全体テスト・差分検査を分けて記録する。人間への新たな確認は不要だが、重大レビュー指摘は実行前に解決する。
