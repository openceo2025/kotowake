# N5 aggregate re-analysis — conditional override safety

Date: 2026-08-01  
Source: aggregate counts already recorded by N5; the consumed 369-row frozen gold was
not reopened or rescored.

Aggregate content accuracy obscures whether an NN repaired a rule failure or destroyed
a rule success. The correct denominators are:

```text
break_rate = breaks / 99 rule-correct cases
fix_rate   = fixes  / 270 rule-wrong cases
net_gain   = (fixes - breaks) / 369
```

The intervals below are two-sided 95% Wilson intervals.

| arm | seed | break rate (95% CI) | fix rate (95% CI) | net gain |
|---|---:|---:|---:|---:|
| selector | 0 | 36.4% (27.6–46.2%) | 1.1% (0.4–3.2%) | −8.9pt |
| selector | 1 | 31.3% (23.0–41.0%) | 1.1% (0.4–3.2%) | −7.6pt |
| selector | 2 | 42.4% (33.2–52.3%) | 1.1% (0.4–3.2%) | −10.6pt |
| matcher | 0 | 21.2% (14.3–30.3%) | 1.1% (0.4–3.2%) | −4.9pt |
| matcher | 1 | 22.2% (15.2–31.4%) | 1.1% (0.4–3.2%) | −5.1pt |
| matcher | 2 | 14.1% (8.6–22.3%) | 1.1% (0.4–3.2%) | −3.0pt |

All six historical NN arms fail the safety gate: they observed breaks, and every net
gain is negative. Override coverage was not recorded by the aggregate-only N5 report,
so it is reported as unavailable rather than reconstructed from gold.

The earlier dev claim was `0/29` breaks. Its exact one-sided 95% upper bound is 9.8%,
so it did not establish a low break probability. With zero observed breaks, at least
299 independently reviewed rule-correct internal-test cases are required to put that
upper bound below 1%.

The reusable implementation is in `kotowake.evaluation.override`. It reports conditional
break/fix rates, Wilson intervals, net gain, coverage, and the exact zero-break upper
bound. `assess_override_release()` fails closed unless the break bound is at most 1%,
no break was observed, at least one override occurred, rule-wrong cases exist, and net
gain is positive. It also requires an `internal_test` dataset ID, manifest commitment,
and measurement-receipt commitment; calibration or hand-written aggregate counts cannot
authorize release.
