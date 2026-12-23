# Evaluation results

Corpus: 1720 documents, 39111 passages. Embeddings: `BAAI/bge-base-en-v1.5`. Reranker: on.

| Metric | Value |
|---|---|
| questions | 23 |
| in_scope | 20 |
| mrr | 0.938 |
| hit@1 | 0.9 |
| hit@3 | 0.95 |
| hit@8 | 1 |
| evidence_recall | 1.0 |
| search_ms_p50 | 4892.9 |
| search_ms_max | 11896.0 |
| provider | gemini/gemini-3.5-flash-lite |
| answer_fact_recall | 1.0 |
| false_refusals | 0 |
| correct_refusals | 3/3 |
| answers_with_invalid_citations | 0 |
| answers_failed | 0 |
| answer_ms_p50 | 3028.8 |

| Question | Type | First relevant rank | Evidence found | Search ms | Answer |
|---|---|---|---|---|---|
| ndpa-breach-deadline | in_scope | 1 | yes | 11896 | all facts |
| ndpa-penalty-major-importance | in_scope | 1 | yes | 11471 | all facts |
| ndpa-dpo-contract | in_scope | 1 | yes | 10323 | all facts |
| gaid-compliance-audit-returns | in_scope | 2 | yes | 8395 | all facts |
| ndpc-registration-major-importance | in_scope | 1 | yes | 5322 | all facts |
| cbn-cyber-incident-reporting | in_scope | 1 | yes | 4685 | all facts |
| cbn-cyber-penetration-test | in_scope | 1 | yes | 4943 | all facts |
| cbn-cyber-vulnerability-scans | in_scope | 1 | yes | 6062 | all facts |
| va-systemic-stablecoin | in_scope | 1 | yes | 2113 | all facts |
| vasp-bank-accounts | in_scope | 1 | yes | 4893 | all facts |
| contactless-limits | in_scope | 1 | yes | 4028 | all facts |
| open-banking-api-categories | in_scope | 1 | yes | 3983 | all facts |
| psb-minimum-capital | in_scope | 1 | yes | 4058 | all facts |
| remittance-aggregator-participants | in_scope | 1 | yes | 4399 | all facts |
| tiered-kyc-level-one | in_scope | 1 | yes | 5508 | all facts |
| aml-record-retention | in_scope | 1 | yes | 4860 | all facts |
| sanctions-nigsac-ofac | in_scope | 1 | yes | 5451 | all facts |
| consumer-enquiry-response | in_scope | 4 | yes | 4505 | all facts |
| consumer-loan-default-notice | in_scope | 1 | yes | 5446 | all facts |
| bvn-watch-list | in_scope | 1 | yes | 4588 | all facts |
| oos-kenya | out_of_scope | - | n/a | 5214 | declined |
| oos-recipe | out_of_scope | - | n/a | 4599 | declined |
| oos-football | out_of_scope | - | n/a | 4272 | declined |

The answers above were written with `LLM_REASONING_EFFORT=low`. The default for
Gemini is now `minimal`, which starts writing seconds earlier; the section on
everyday questions below was measured with it.

## The small image

`Dockerfile.light` runs in 512 MB by embedding questions with an 8-bit copy of
the same model and letting the language model (`gemini-3.5-flash-lite`) put the
results in order instead of the local cross-encoder. Both were given the 20
in-scope questions above and 53 more, each written from one rule picked at
random from the library, so its source is known.

| | Full image | Small image |
|---|---|---|
| 53 questions: the exact passage was among the results | 52 | 53 |
| 53 questions: right document in the first three | 51 | 51 |
| 53 questions: right document first | 45 | 45 |
| 20 questions: every fact needed was among the results | 20 | 20 |
| 20 questions: right document first | 18 | 18 |

Differences of one or two questions are within chance. The 53 questions were
written by the same language model that does the ranking, which may favour the
small image; the 20 were written and checked by hand.

## Everyday questions

44 more questions were written from randomly picked rules without using the
rules' own terms ("leaked", not "breach"). The glossary in
`src/retrieval/wording.py` was finished without looking at how they did.

| 44 questions: among the 30 passages that are ranked | Without glossary | With glossary |
|---|---|---|
| the right document | 37 | 40 |
| the exact passage | 26 | 29 |

It changed nothing for the 53 questions above, which already use the rules'
terms. For the 29 questions whose rule can be found, the small image then wrote
the answers. Skipping the ranking step and handing over 24 passages instead
would be faster, but the writer then overlooks the rule more often:

| 29 questions | Ranked, 8 passages | Unranked, 24 passages |
|---|---|---|
| answer cites the rule | 29 | 22 |
| wrongly declined | 0 | 5 |

Since then a question is declined only when a second model agrees. The full
set-up answered all 20 in-scope and all 29 everyday questions from the right
rule and declined the 3 off-topic ones. For most of that run the first model
was over its daily quota, so many of the answers came from the stand-in,
`gemini-3.1-flash-lite`.

## The backup company

With `LLM_BACKUP_API_KEY`, Groq's models answer when Gemini's cannot. They were
given 9 in-scope questions and 2 off-topic ones, mostly from the graded set,
with `gpt-oss-20b` ranking the results. Groq's free plan allows few questions a
minute, so this is a smaller sample than the others.

| | `gpt-oss-120b` | `qwen3.8-27b` |
|---|---|---|
| Right answer | 8 of 9 | 8 of 9 |
| Off-topic question declined | 2 of 2 | 2 of 2 |
| Median time to a full answer | 0.8 s | 2.3 s |

The first model's miss was a question it wrongly declined, which the second
one answered; the second one's was a rate limit, not a wrong answer. It ran
with reasoning on, which has since been turned off for it to save allowance;
2 in-scope questions and 1 off-topic one were then answered correctly in about
a second.
