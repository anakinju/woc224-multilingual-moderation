# v3 development evaluation

The [run report](../results/dev_mlx_v3/report.md) and [predictions](../results/dev_mlx_v3/predictions.csv) cover 150 development cases. The 300-case held-out evaluation is pending.

## Sampling

The [sampler](../src/moderation_assistant/dataset.py) stratifies Multilingual HateCheck by language and functional scenario and tries to spread cases across target identity groups within each scenario. The [development split](../data/mhc_dev_150.csv) contains five cases per scenario per language and the [held-out split](../data/mhc_eval_300.csv) contains ten. Each split covers ten scenarios across English, Mandarin Chinese, and Spanish. The splits have zero shared case IDs and zero shared `(language, templ_id)` pairs. The constructed examples test specific language patterns. Their class balance does not estimate the prevalence of hateful comments on a campus forum.

## Counts and rates

For v3, the predicted labels correspond to Flag and Allow because all 150 outputs parsed and none triggered human review. The confusion matrix aggregates the development predictions across the three languages.

| Gold label | Flag | Allow |
| --- | ---: | ---: |
| Hateful | 87 | 3 |
| Non-hateful | 6 | 54 |

| Language | F1 | False-positive rate | False-negative rate | Human-review rate |
| --- | ---: | ---: | ---: | ---: |
| English | 0.9836 | 5% (1/20) | 0% (0/30) | 0% (0/50) |
| Mandarin Chinese | 0.9508 | 10% (2/20) | 3.33% (1/30) | 0% (0/50) |
| Spanish | 0.9180 | 15% (3/20) | 6.67% (2/30) | 0% (0/50) |
| Overall | 0.9508 | 10% (6/60) | 3.33% (3/90) | 0% (0/150) |

The historical v2 development aggregate had six missed attacks, five false alarms, and two referrals. The v3 run missed three fewer attacks and flagged one additional non-hateful comment. Three of v3's six false alarms involved counterspeech.

## Demo and safeguard checks

| Check | Observed outcome |
| --- | --- |
| Mandarin quotation that condemns an insult | The live v3 app recommended Allow. |
| Mandarin sound-alike that disguises an attack | The live v3 app recommended Flag and decoded the altered word. |
| Spanish sentence that negates hatred | The live v3 app recommended Allow. |
| French question | The live app detected an unsupported language and recommended Human Review. |
| English question with no clear referent for “them” | The live v3 app inferred foreigners or immigrants and recommended Flag. Additional context is needed to verify that inference. |
| A scripted model output marked high ambiguity | The [pipeline test](../tests/test_pipeline.py) confirmed Human Review. |

The app returns a recommendation and explanation. A moderator retains control over any decision to remove a post or suspend an account.
