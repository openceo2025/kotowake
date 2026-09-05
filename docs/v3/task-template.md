# KOTOWAKE V3 Task Card Template

Copy this file for one bounded implementation unit. Delete every placeholder
before marking the card OPEN.

```markdown
# <TASK-ID> — <TITLE>

Status: DRAFT | OPEN | READY_FOR_REVIEW | ACCEPTED | BLOCKED

Contract: <document and exact sections>
Base commit: <full SHA>
Default model/effort: <model and effort>

## 1. Objective

<One measurable outcome.>

## 2. Inputs and fixed assumptions

- <versioned input>
- <mathematical behavior already decided>

## 3. Allowed paths

<Exact write allowlist.>

## 4. Forbidden paths and actions

<Exact boundaries, including protected data.>

## 5. Fixed public API or artifact schema

<Names, types, validation rules, exceptions, serialization.>

## 6. Test-first implementation sequence

1. <first failing test>
2. <smallest implementation>

## 7. Mandatory tests and fixed expected results

- <input -> exact expected result>

## 8. Commands

<targeted tests>
<full WSL2 tests>
<diff and allowlist checks>

## 9. Acceptance criteria

1. <measured gate>

## 10. Stop and escalation conditions

- <ambiguity or failure that the implementation model must not resolve>

## 11. Completion authority

Implementer may report READY_FOR_REVIEW.
Only <independent reviewer role> may mark ACCEPTED.
```

A card is invalid if it says “use best judgment,” leaves the write scope open,
or lets its implementer change the contract or acceptance threshold.
