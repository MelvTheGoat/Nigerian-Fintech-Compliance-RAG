# Evaluation results

Corpus: 1720 documents, 39068 passages. Embeddings: `BAAI/bge-base-en-v1.5`. Reranker: on.

| Metric | Value |
|---|---|
| questions | 23 |
| in_scope | 20 |
| mrr | 0.942 |
| hit@1 | 0.9 |
| hit@3 | 1 |
| hit@8 | 1 |
| evidence_recall | 0.95 |
| search_ms_p50 | 3575.8 |
| search_ms_max | 4252.2 |

| Question | Type | First relevant rank | Evidence found | Search ms |
|---|---|---|---|---|
| ndpa-breach-deadline | in_scope | 1 | yes | 4130 |
| ndpa-penalty-major-importance | in_scope | 1 | yes | 4252 |
| ndpa-dpo-contract | in_scope | 1 | yes | 3758 |
| gaid-compliance-audit-returns | in_scope | 2 | yes | 3852 |
| ndpc-registration-major-importance | in_scope | 1 | yes | 3830 |
| cbn-cyber-incident-reporting | in_scope | 1 | yes | 3464 |
| cbn-cyber-penetration-test | in_scope | 1 | yes | 3642 |
| cbn-cyber-vulnerability-scans | in_scope | 1 | yes | 3663 |
| va-systemic-stablecoin | in_scope | 1 | no | 956 |
| vasp-bank-accounts | in_scope | 1 | yes | 2611 |
| contactless-limits | in_scope | 1 | yes | 3071 |
| open-banking-api-categories | in_scope | 1 | yes | 3176 |
| psb-minimum-capital | in_scope | 1 | yes | 3216 |
| remittance-aggregator-participants | in_scope | 1 | yes | 3576 |
| tiered-kyc-level-one | in_scope | 1 | yes | 3915 |
| aml-record-retention | in_scope | 1 | yes | 3574 |
| sanctions-nigsac-ofac | in_scope | 1 | yes | 4022 |
| consumer-enquiry-response | in_scope | 3 | yes | 3246 |
| consumer-loan-default-notice | in_scope | 1 | yes | 3802 |
| bvn-watch-list | in_scope | 1 | yes | 2634 |
| oos-kenya | out_of_scope | - | n/a | 3731 |
| oos-recipe | out_of_scope | - | n/a | 3483 |
| oos-football | out_of_scope | - | n/a | 3357 |
