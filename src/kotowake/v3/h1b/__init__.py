"""H1-B: catch rewriting errors before answering (exploratory, no sealed split).

H1 showed that rewriting one line at a time and letting the logic core answer
beats the same small LLM answering alone, and that every remaining failure was
a rewriting error. H1-B reads every line a second time in another form (V2, a
multiple-choice restatement), keeps both readings where they disagree, computes
the answer under each combination, and asks only when the answer changes.

The H1 package is imported read-only; its measured code is not modified.
The plan and the fixed judgement are in docs/v3/tasks/H1-B-rewrite-verification.md.
"""
