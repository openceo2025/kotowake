# R1-B — 型付き意味プログラムをM1へコンパイルする

版: `r1-semantic-compiler.1` / 状態: 独立契約レビュー・実装済み。[検証結果](R1-B-semantic-compiler-result.md)

目的: [R1](R1-connection.md)のC1〜C8を、手書きFactorGraphでなく注入した意味プログラムから通す。R1-AとM0/M1の数理・APIは変更しない。

## 1. 有限の入力言語

以下のfrozen dataclassを`program.py`へ追加する。ID、ConstantRef、VariableRef、TypedEquality、Literal、TruthQueryは既存core型を再利用する。tuple/型を厳格に検査し、文字列から意味を推測しない。

```text
SortDomain(sort: SortId, values: tuple[SymbolId,...])
FunctionSignature(id: PredicateId, input_sort: SortId, output_sort: SortId)
AttributeSlot(id: VarId, function: FunctionSignature, entity: ConstantRef)
SourceBundle(source_id: SourceId, statements: tuple[TypedEquality|Literal,...])
SlotQuery(slot_id: VarId)
MeaningProgram(domains, slots, sources, query: SlotQuery|TruthQuery)
add_source(program, source) -> MeaningProgram
```

意味は「個体eの属性f(e)を、output_sortの有限領域から一つ選ぶ」。名前はこの属性の一例にすぎない。所有は役割付きground Literalで記述する。候補内の指示対象はこの段階では注入済みであり、所有関係から未知の指示対象を検索する一般的なquery joinは対象外。

全sortは一つの非空・重複なしdomainを持つ。domain値/宣言順は集合として正準化する。各slotのentityは入力sortに一致し、登録済み定数でなければならない。slot ID重複、同じ(function ID, entity)への二重slot宣言、function IDの異なる署名、functionとevidence述語のID衝突を拒否する。

TypedEqualityはslotへのVariableRefまたは登録済みConstantRef間の同sort等値。VariableRefのid/sortは宣言と完全一致させる。未登録の値/変数/質問slotを拒否。Literal/TruthQueryのatomはgroundのみ、定数は登録済み、同じpredicate IDの署名は全atomで同一にする。一般的な規則・量化・時制・曖昧なsort推定は入れない。

SourceBundle内は声明の集合（順序/重複/等値の左右は意味でない）として正準化する。同じsource IDの同じ集合は一件にまとめ、違う集合は`SourceConflict`で拒否する。add_sourceは追記後にこの検査を行い、既存programを変更しない。訂正/撤回は新規意味であり今回は扱わない。

## 2. コンパイル意味論

```text
required_cells(program) -> int
compile_program(program, *, max_cells: int) -> CompiledProgram
CompiledProgram(program, graph, query, trace)
```

各slotを一つのValueVarへ写す。Literalに現れる各ground atom（TruthQuery atomも含む）を一つのEvidenceVarへ写す。正/負の観測の有無をそれぞれORしたビットが唯一の許可状態となる: 無記録N、正のみT、負のみF、両方B。これは渡された**完全な観測台帳についての状態**であり、現実が偽という閉世界仮定ではない。無記録を一様分布にしない。

全TypedEqualityの連言と上記の証拠状態を満たす割当でlog potential=0、それ以外は-inf。**プログラム全体を一つのjoint TableFactor**にする。元sourceを独立した確率的証拠として掛け合わせず、同じsourceを別dependence groupへ分割する迂回もしない。これは小問題の基準コンパイラであり、効率的な因子分解はR4の課題。

属性はこの限定言語では単値のhard constraint。等値制約の衝突は不整合、肯定/否定の観測併存はB。属性の値競合を自動的にBへ変換しない。値未指定の属性は宣言domain上で一様に残る。

内部のslot/evidence VarIdは別の生成名前空間を使い、利用者IDと直接混在させない。joint factor/source/groupの生成IDは正準programのSHA256に基づく。生成SourceIdが入力台帳IDと一致すれば決定的に別IDへずらす。SHA256を意味の正しさの証明とは呼ばない。

CompilationTraceは版、joint factor ID、生成source ID、元source ID一覧、slot→内部VarId対応、atom→内部VarId/状態/正負の元source一覧を保持する。CompiledProgramは正準program自体も保持する。これにより、M1の生成因子から入力声明まで辿れる。最小証明とは呼ばない。

required_cellsはslot domain積×4^(atom数)。正の整数max_cells（bool不可）を超える場合、tableを生成する前に`CompileLimit(required, limit)`。暗黙の間引き/近似はしない。定数だけの不一致等値も全セルを-infにする。

## 3. R1-Aへつなぐ

```text
ProgramCandidate(candidate_id: str, program: MeaningProgram, weight: Fraction)
ProgramBatch(question_id: str, candidates: tuple[ProgramCandidate,...], search_complete: bool)
evaluate_program_batch(batch, *, max_compile_cells, max_assignments, max_total_assignments)
  -> ProgramBatchResult(status, mixture, compilations, required_cells, unresolved_mass)
select_candidate(batch, candidate_id: str) -> ProgramBatch
```

batchの重み・ID・回答空間の検査はR1-Aと同じ。コンパイル前に全programのrequired_cells合計を調べ、max_compile_cellsを超える場合は`COMPILE_LIMIT`、mixture=None、compilations=()、unresolved_mass=1で返す。一件もtable生成やM1実行をしない。成功時は全候補を元の重みのままR1-Aへ渡し、status=`EVALUATED`、mixtureとCompilationTrace全件、mixtureの未解決質量を返す。入力型/意味不正は実行前に例外として拒否し、残りを再正規化しない。

select_candidateは探索完了batchに対する、呼出し側の**解釈全体の明示選択**にだけ使う。指示対象だけが確定しても他の曖昧さが残る場合には使わない。探索未完了batchや未知IDは拒否し、許可された場合だけその候補を重み1、search_complete=Trueの新batchへ写す。C4では候補間の唯一の差が指示対象である。自動選択や自然文解釈は行わない。実行レポートには選択前/後のbatchを記録し、選択があったことを隠さない。

## 4. 独立参照と受入

公開参照APIは `evaluate_reference(program) -> ReferenceResult(domain, probabilities, inconsistent)`。
確率はFraction tuple、不整合時は同じ回答domain上の全要素0を返す。

`reference.py`の参照計算は、同じimmutable入力型のみ共有し、compiler/required_cells/R1-A/M1を呼ばない。等値連結成分とdomain/定数の整合性を直接調べ、質問成分の許可値へ等確率を与える。Literalの正負を直接集計して四値を得る。これとコンパイル経路のdomain/確率/不整合を比較する。

C1: name(me)=ハル、name(me)=name(dog)、Owns(me,dog)からname(dog)=ハル。C2: 二解釈の犬が共にハルならANSWER。C3: ハル/アキなら各1/2でCLARIFY。C4: 明示選択した解釈に1。C5: 観測N/Bを正確に区別。C6: source再送は同一出力、衝突再利用は拒否。C7: ID全単射改名、宣言/声明順序、等値左右、無関係属性追加（予算内）で回答不変。C8: 未登録/異sort/型不正、compile/推論予算超過、候補欠落、全候補不整合を区別し、確信ある回答へ化けない。

独立参照との比較を複数の等値連結/定数配置で行い、観測の所有役割交換が別atomになることも試験する。浮動小数比較は既存R1-Aと同じ絶対1e-12。確信閾値は追加しない。

`python -m kotowake.v3.connection.semantic_demo`はstdoutのJSONのみ。注入意味入力のC1〜C8を対話形式の説明と結果で示し、元source→生成因子→M1結果を残す。日本語自由入力の理解とは表示しない。

## 5. 許可パスと完了

- 新規: `src/kotowake/v3/connection/{program,compiler,reference,pipeline,semantic_demo}.py`
- 追加exportのみ: `src/kotowake/v3/connection/__init__.py`
- 新規: `tests/v3/test_r1_semantic_compiler.py`、`tests/v3/test_r1_reference.py`
- 本カード、`docs/v3/tasks/R1-B-semantic-compiler-result.md`
- 状態同期のみ: AGENTS.md §20、README/CLAUDE、docs/v3のREADME/tasks/research-plan/low-effort-playbook、tasks/R1-connection.md

既存core、mixture.py、既存テスト、v2、依存、評価データは変更しない。契約の独立レビュー後に実装し、対象/公式WSL2全体テスト、独立コードレビュー、diff検査を行う。C1〜C8と独立参照が通れば、限定された「注入意味→回答接続」としてR1完了を判定する。R2〜R5や学習・自然日本語の能力は未達のまま。
