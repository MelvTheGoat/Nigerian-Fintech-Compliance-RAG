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
| search_ms_p50 | 4773.2 |
| search_ms_max | 6049.2 |
| provider | gemini/gemini-3.5-flash-lite |
| answer_fact_recall | 1.0 |
| false_refusals | 0 |
| correct_refusals | 3/3 |
| answers_with_invalid_citations | 0 |
| answers_failed | 0 |
| answer_ms_p50 | 2736.9 |

| Question | Type | First relevant rank | Evidence found | Search ms | Answer |
|---|---|---|---|---|---|
| ndpa-breach-deadline | in_scope | 1 | yes | 5930 | all facts |
| ndpa-penalty-major-importance | in_scope | 1 | yes | 6049 | all facts |
| ndpa-dpo-contract | in_scope | 1 | yes | 5033 | all facts |
| gaid-compliance-audit-returns | in_scope | 2 | yes | 5448 | all facts |
| ndpc-registration-major-importance | in_scope | 1 | yes | 4976 | all facts |
| cbn-cyber-incident-reporting | in_scope | 1 | yes | 4210 | all facts |
| cbn-cyber-penetration-test | in_scope | 1 | yes | 4534 | all facts |
| cbn-cyber-vulnerability-scans | in_scope | 1 | yes | 4946 | all facts |
| va-systemic-stablecoin | in_scope | 1 | yes | 1277 | all facts |
| vasp-bank-accounts | in_scope | 1 | yes | 3174 | all facts |
| contactless-limits | in_scope | 1 | yes | 4334 | all facts |
| open-banking-api-categories | in_scope | 1 | yes | 4582 | all facts |
| psb-minimum-capital | in_scope | 1 | yes | 4773 | all facts |
| remittance-aggregator-participants | in_scope | 1 | yes | 5077 | all facts |
| tiered-kyc-level-one | in_scope | 1 | yes | 5565 | all facts |
| aml-record-retention | in_scope | 1 | yes | 5644 | all facts |
| sanctions-nigsac-ofac | in_scope | 1 | yes | 5532 | all facts |
| consumer-enquiry-response | in_scope | 4 | yes | 4454 | all facts |
| consumer-loan-default-notice | in_scope | 1 | yes | 5325 | all facts |
| bvn-watch-list | in_scope | 1 | yes | 3497 | all facts |
| oos-kenya | out_of_scope | - | n/a | 4565 | declined |
| oos-recipe | out_of_scope | - | n/a | 4360 | declined |
| oos-football | out_of_scope | - | n/a | 4053 | declined |
