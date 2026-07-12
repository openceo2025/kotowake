# Tokenizer Inspection: Japanese Particle Segmentation

**Date:** 2026-07-12
**Purpose:** Verify whether candidate tokenizers for distillation satisfy CLAUDE.md §2.7:
> "助詞・文末形態素が必ず単独トークンになることを最優先。助詞が分断されるトークナイザは本プロジェクトでは欠陥である。"

## Test Sentence

```
花子は報告書を確認していない。
```

Target particles: `は` (topic), `を` (object), `ない` (negation), `て`+`い` (progressive)

## Results

| Tokenizer | Type | `は` | `を` | `ない` | Verdict |
|-----------|------|------|------|--------|---------|
| **google/mt5-small** | SentencePiece | ✗ `子は` | ✗ `を確認` | ✗ `していない` | ❌ DEFECTIVE |
| **rinna/japanese-gpt2-small** | SentencePiece (Japanese) | ✗ `子は` | ✗ `を確認し` | ✗ `ていない` | ❌ DEFECTIVE |
| **cl-tohoku/bert-base-japanese** | WordPiece + MeCab | ✓ `は` | ✓ `を` | ✓ `ない` | ✅ PASS |

## Detailed Analysis

### mT5-small (SentencePiece)

```
花子は報告書を確認していない。
['▁', '花', '子は', '報告書', 'を確認', 'していない', '。']
                         ^^^^^^   ^^^^^^^^^^
                         を fused  してい+ない fused
```

- `は` (topic marker) is fused into `子は` — cannot distinguish topic from name
- `を` (object marker) is fused into `を確認` — object role marker lost
- `していない` is a single token — negation, progressive, and verb stem all fused
- `がなければ` becomes one token in other examples — conditional + subject both lost

### cl-tohoku/bert-base-japanese (WordPiece + MeCab)

```
花子は報告書を確認していない。
['花', '##子', 'は', '報告', '書', 'を', '確認', 'し', 'て', 'い', 'ない', '。']
          ^^  ^^        ^^  ^^  ^^  ^^  ^^  ^^  ^^
          All particles isolated as individual tokens
```

- MeCab pre-segmentation correctly identifies morpheme boundaries
- WordPiece only splits unknown/rare subwords
- Every particle/logical operator is a standalone token

## Root Cause

SentencePiece (used by mT5, rinna/gpt2) is a purely statistical subword tokenizer with
no linguistic knowledge of Japanese morphology. It optimizes for compression, not for
morphological boundaries. Japanese particles are short (1-2 characters) and frequently
co-occur with adjacent words, so SentencePiece statistically merges them.

WordPiece + MeCab (used by cl-tohoku/bert) applies MeCab morphological analysis first,
producing morpheme boundaries. WordPiece then only splits unknown morphemes. This
guarantees particle isolation.

## Recommendation

**Do NOT use raw SentencePiece models (mT5, rinna/gpt2) for the input layer.**

Options (priority order):

### Option A: UniDic pre-tokenization + small BPE/WordPiece model
- Apply UniDic/SudachiPy morphological analysis to segment text into morphemes
- Insert spaces between morphemes before tokenization
- Train or use a tokenizer that respects pre-tokenization boundaries
- Most compatible with existing KOTOWAKE infrastructure (SudachiPy is already used)

### Option B: Use BERT-based encoder for input layer
- cl-tohoku/bert-base-japanese + lightweight decoder head
- Encoder already handles particle isolation correctly
- Only needs a decoder for JIR text generation
- Larger model size but proven tokenization quality

### Option C: Character-level encoder
- No tokenization issues at all
- Very small model
- May lose some semantic generalization across character sequences
- Fallback if A and B prove infeasible

### Option D: Custom SentencePiece model trained on UniDic-segmented text
- Train SentencePiece on pre-segmented Japanese corpus
- Mark morpheme boundaries as hard segmentation points
- Result: particle-isolating SentencePiece model
- Compatible with mT5 architecture

## For Distillation Planning

The 175 accepted pairs in `data/phaseC_dev/accepted_filtered.jsonl` are ready for
training, but the tokenizer question MUST be resolved before starting fine-tuning.
Otherwise the model will learn to map from defective token sequences to JIR, and
particle-based logical operators will be invisible to the model.

**Next action:** Prototype Option A (UniDic pre-tokenization of accepted pairs)
and measure whether particle isolation is achieved.
