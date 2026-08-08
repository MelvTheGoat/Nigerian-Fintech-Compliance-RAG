# Evaluation results

_Generated 2026-08-08T21:57:51Z in 1.0s._

| setting | value |
| --- | --- |
| questions | 60 |
| corpus | 6 documents, 100 passages |
| embedder | `onnx:all-MiniLM-L6-v2` |
| chunking | `section` |
| reranking | off |
| generation | `stub` / `stub-extractive` |
| judge | `stub-lexical` |
| authoritative corpus | False |

## Retrieval

Scored over 50 labelled questions.

| metric | value |
| --- | --- |
| recall@1 | 0.710 |
| recall@3 | 0.850 |
| recall@5 | 0.960 |
| recall@10 | 0.980 |
| hit@1 | 0.760 |
| hit@3 | 0.880 |
| hit@5 | 0.980 |
| hit@10 | 1.000 |
| MRR | 0.842 |

No retrieval misses: every labelled question had a relevant passage in the top 10.

## Generation

| metric | value |
| --- | --- |
| groundedness (in-scope) | 1.000 |
| citation validity (in-scope) | 1.000 |
| key-fact recall | 0.726 |
| refusal correctness (out-of-scope) | 0.400 |
| false refusal rate (in-scope) | 0.060 |

In-scope questions: 50. Out-of-scope questions: 10.

### Failures by kind

| kind | count |
| --- | --- |
| false_refusal | 3 |
| missing_key_fact | 12 |
| missing_refusal | 6 |

<details><summary>Individual failures</summary>

- `ndpa-breach-content` **missing_key_fact** — categories, consequences
- `ndpa-lawful-basis` **missing_key_fact** — consent, legitimate interests, legal obligation
- `ndpa-principles` **missing_key_fact** — accurate
- `ndpa-portability` **false_refusal** — refused an in-scope question
- `ndpa-portability` **missing_key_fact** — machine-readable
- `ndpa-registration` **false_refusal** — refused an in-scope question
- `ndpa-registration` **missing_key_fact** — six months
- `ndpa-household` **missing_key_fact** — household
- `ndpa-security` **missing_key_fact** — encryption
- `kyc-tier1` **missing_key_fact** — 50,000, 300,000
- `aml-tipping-off` **missing_key_fact** — not disclose
- `cyber-ciso` **false_refusal** — refused an in-scope question
- `cyber-ciso` **missing_key_fact** — Chief Information Security Officer
- `lic-mmo` **missing_key_fact** — not grant loans
- `lic-psb-rural` **missing_key_fact** — 25%, rural
- `oos-kenya` **missing_refusal** — Based on the retrieved provisions:

- A data controller or data processor shall not transfer personal data from Nigeria to another country unless the recipient of the personal data is subject to a law
- `oos-gdpr-fines` **missing_refusal** — Based on the retrieved provisions:

- Where the Commission determines that a data controller or data processor has violated this Act, the Commission may impose a sanction. In the case of a data contro
- `oos-tax-rate` **missing_refusal** — Based on the retrieved provisions:

- This file is a structured **summary written for testing this retrieval system**. It is not the Nigeria Data Protection Act 2023 and it is not verbatim law. [S1]
-
- `oos-sec-crypto` **missing_refusal** — Based on the retrieved provisions:

- A Payment Service Bank licence permits the holder to accept deposits from individuals and small businesses, carry out payments and remittance services within Nige
- `oos-mpr` **missing_refusal** — Based on the retrieved provisions:

- Failure to comply with this Framework attracts the penalties prescribed under the Banks and Other Financial Institutions Act and applicable Central Bank circulars
- `oos-ncc-sim` **missing_refusal** — Based on the retrieved provisions:

- A data controller or data processor of major importance shall register with the Commission through the Commission's online registration portal, and shall renew th

</details>
