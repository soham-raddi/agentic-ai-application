# Evaluation summary

Model(s): openai/gpt-oss-20b. Questions per config: full 3, no_critic 3, no_profiler 3, det_critic_only 3.

**Only 3 auto-scored questions.** Differences between configs at this sample size are not meaningful; treat this table as a check that the harness works.

## Accuracy

| Metric | full | no_critic | no_profiler | det_critic_only |
|---|---:|---:|---:|---:|
| Overall | 100.0% | 100.0% | 100.0% | 100.0% |
| Lookup (n=0/0/0/0) | n/a | n/a | n/a | n/a |
| Aggregation (n=1/1/1/1) | 100.0% | 100.0% | 100.0% | 100.0% |
| Comparison (n=1/1/1/1) | 100.0% | 100.0% | 100.0% | 100.0% |
| Multi step (n=1/1/1/1) | 100.0% | 100.0% | 100.0% | 100.0% |

## Process

| Metric | full | no_critic | no_profiler | det_critic_only |
|---|---:|---:|---:|---:|
| First-try step success rate | 100.0% | 100.0% | 91.7% | 100.0% |
| Average attempts per step | 1.00 | 1.00 | 1.08 | 1.00 |
| Average steps per question | 3.67 | 3.67 | 4.00 | 3.67 |
| Average tokens per question | 13,286 | 9,799 | 11,556 | 9,809 |
| Average latency per question (s) | 82.36 | 67.05 | 80.39 | 56.61 |
| Questions with a failed step | 0 | 0 | 0 | 0 |

## Critic catches by layer (attempts rejected)

| Metric | full | no_critic | no_profiler | det_critic_only |
|---|---:|---:|---:|---:|
| Deterministic `[det]` | 0 | 0 | 0 | 0 |
| LLM `[llm]` | 0 | 0 | 1 | 0 |

## Failure categories (questions affected)

| Metric | full | no_critic | no_profiler | det_critic_only |
|---|---:|---:|---:|---:|
| Wrong column | 0 | 0 | 0 | 0 |
| Wrong logic | 0 | 0 | 1 | 0 |
| Crashed code | 0 | 0 | 0 | 0 |
| Ungrounded report | 0 | 0 | 0 | 0 |
| Timeout | 0 | 0 | 0 | 0 |
| Agent error | 0 | 0 | 0 | 0 |

A question can appear in several failure categories, and is counted even when the critic loop recovered from the problem.

- **Wrong column**: a step used a column that does not exist (critic catch or KeyError)
- **Wrong logic**: the answer was wrong although no step failed, or the LLM critic rejected a step
- **Crashed code**: a step raised an error other than a timeout
- **Ungrounded report**: the final report kept numbers that no step output supports
- **Timeout**: a step hit the execution timeout
- **Agent error**: the run itself raised an exception and produced no report

## Configs

- `full`: everything on
- `no_critic`: critic always passes (first try only)
- `no_profiler`: profile has column names only
- `det_critic_only`: deterministic critic only
