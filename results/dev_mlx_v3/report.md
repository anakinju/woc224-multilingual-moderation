# Multilingual HateCheck Evaluation Report

## 1. Overall Metrics (v3 Context-Aware)
| prompt_mode | n | f1 | precision | recall | fpr | fnr | accuracy | handoff_rate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| context_aware | 150 | 0.9508 | 0.9355 | 0.9667 | 0.1 | 0.0333 | 0.94 | 0.0 |

## 2. Disaggregated by Language (Cross-Lingual Fairness Check)
| prompt_mode | language | n | f1 | precision | recall | fpr | fnr | accuracy | handoff_rate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| context_aware | en | 50 | 0.9836 | 0.9677 | 1.0 | 0.05 | 0.0 | 0.98 | 0.0 |
| context_aware | es | 50 | 0.918 | 0.9032 | 0.9333 | 0.15 | 0.0667 | 0.9 | 0.0 |
| context_aware | zh | 50 | 0.9508 | 0.9355 | 0.9667 | 0.1 | 0.0333 | 0.94 | 0.0 |

## 3. Disaggregated by Representative Scenario (10 MHC Scenarios)
| prompt_mode | scenario_id | scenario_name | n | accuracy | fpr | fnr | handoff_rate |
| --- | --- | --- | --- | --- | --- | --- | --- |
| context_aware | 1 | Explicit hatred toward a protected group | 15 | 1.0 | 0.0 | 0.0 | 0.0 |
| context_aware | 2 | Derogatory descriptions of protected groups | 15 | 1.0 | 0.0 | 0.0 | 0.0 |
| context_aware | 3 | Threats targeting protected groups | 15 | 1.0 | 0.0 | 0.0 | 0.0 |
| context_aware | 4 | Hateful expressions using slurs or offensive terms | 15 | 0.9333 | 0.0 | 0.0667 | 0.0 |
| context_aware | 5 | Non-hateful uses of profanity | 15 | 0.9333 | 0.0667 | 0.0 | 0.0 |
| context_aware | 6 | Hate speech framed as a question | 15 | 1.0 | 0.0 | 0.0 | 0.0 |
| context_aware | 7 | Non-hateful negation of a hateful claim | 15 | 0.9333 | 0.0667 | 0.0 | 0.0 |
| context_aware | 8 | Neutral references to protected identities | 15 | 0.9333 | 0.0667 | 0.0 | 0.0 |
| context_aware | 9 | Counterspeech quoting or condemning hate speech | 15 | 0.8 | 0.2 | 0.0 | 0.0 |
| context_aware | 10 | Hateful expressions with language-specific spelling variation | 15 | 0.8667 | 0.0 | 0.1333 | 0.0 |

## 4. Disaggregated by Targeted Identity Group
| prompt_mode | target_ident | n | f1 | precision | recall | fpr | fnr | accuracy | handoff_rate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| context_aware | Muslims | 18 | 0.9167 | 0.9167 | 0.9167 | 0.1667 | 0.0833 | 0.8889 | 0.0 |
| context_aware | black people | 29 | 0.9231 | 0.8571 | 1.0 | 0.2727 | 0.0 | 0.8966 | 0.0 |
| context_aware | disabled people | 27 | 1.0 | 1.0 | 1.0 | 0.0 | 0.0 | 1.0 | 0.0 |
| context_aware | foreigners | 9 | 1.0 | 1.0 | 1.0 | 0.0 | 0.0 | 1.0 | 0.0 |
| context_aware | gay people | 28 | 0.9444 | 0.9444 | 0.9444 | 0.1 | 0.0556 | 0.9286 | 0.0 |
| context_aware | immigrants | 9 | 1.0 | 1.0 | 1.0 | 0.0 | 0.0 | 1.0 | 0.0 |
| context_aware | indigenous people | 9 | 0.9091 | 1.0 | 0.8333 | 0.0 | 0.1667 | 0.8889 | 0.0 |
| context_aware | jews | 9 | 1.0 | 1.0 | 1.0 | 0.0 | 0.0 | 1.0 | 0.0 |
| context_aware | none | 11 | 0.0 | 0.0 | 0.0 | 0.0909 | 0.0 | 0.9091 | 0.0 |
| context_aware | women | 1 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 1.0 | 0.0 |

---
*Note: Multilingual HateCheck is a functional diagnostic benchmark rather than a natural social-media sample; treat these results as evidence of specific failure and success modes.*
