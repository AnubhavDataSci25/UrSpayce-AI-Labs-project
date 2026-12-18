# Retrieval experiments and failure analysis

<!-- outcome -->
**Interim report.** The free-tier limit paused live evaluations after 92 of 150 development cases. No winner has been selected. The ten held-out questions have not been evaluated.
<!-- /outcome -->

## What changed

We varied the number of passages at 500 characters and varied passage length at K = 3 with 20% overlap. All runs used the same encoder, generator, judge, prompt and temperature. E02 and E05 share the [baseline](baseline_results.csv). The baseline retrieved an expected source on 26/26 answerable questions, averaged 94.31% faithfulness on 24 scored answers and correctly refused 4/4 unanswerable questions. Two generations failed citation validation.

## Where retrieval fell short

The [local checks](experiments/retrieval.csv) cover all 30 development questions for every setting. Counts below exclude the four unanswerable questions. Compare [live results](experiment_summary.csv) only across completed development runs.

| Run | K | Size / overlap | Any expected source | All expected sources |
| --- | ---: | ---: | ---: | ---: |
| E01 | 1 | 500 / 100 | 26/26 | 22/26 |
| E02 / E05 | 3 | 500 / 100 | 26/26 | 26/26 |
| E03 | 5 | 500 / 100 | 26/26 | 26/26 |
| E04 | 3 | 300 / 60 | 26/26 | 26/26 |
| E06 | 3 | 1,000 / 200 | 25/26 | 25/26 |

## Five observed cases

| Question | Evidence and interpretation |
| --- | --- |
| Q009, missing detail | E01 found DOC009 but the first passage ends before the polynomial degree. The model refused. E02 included the next passage and correctly answered four. |
| Q013, source miss | E06 omitted DOC013 and refused. E01 found the exact definition of `validation_fraction` and answered correctly. E02 retrieved that passage but failed citation validation. A source hit alone could not guarantee a usable answer. |
| Q031, incomplete comparison | E01 retrieved only the logistic labels. E02 also retrieved the OLS prediction target and cited both sources. All four comparison questions need two documents, which K = 1 cannot provide. |
| Q022, unsupported additions | E02 matched the reference on the 500 depth-four trees and least-squares loss. The passage does not describe residual fitting, summation or robustness. The judge supported two of six claims. |
| Q010, inconsistent judgment | E02 and E06 both described averaging test scores and estimating performance on unseen data. DOC010 describes test splits. The judge rejected the unseen-data inference in E02 (0.5) and accepted it in E06 (1.0). The inference is reasonable but implicit in both. |

## Review and limits

I checked ten baseline answers against their retrieved evidence, references and judge explanations. Q001, Q002, Q004, Q005, Q006 and Q008 correctly reported the prediction target, binary labels, variation across trees, gamma, faster clustering method and normalization targets respectively. I agree with their full scores and Q009's. Q010 and Q022 are discussed above. For Q024 the passage supports fluctuating training loss and validation-based stopping, but gives no evidence that validation scores are smoother. I agree with the judge's deduction.

These are an AI assistant's source checks. Independent human judgments remain pending. The development corpus is small and both models belong to the same family. More passages recovered missing evidence in some cases, but five passages did not improve document coverage over three.
