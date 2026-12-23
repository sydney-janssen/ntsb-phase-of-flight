# Classifying the Phase of Flight in NTSB Accident Reports

When a plane has an accident, the NTSB writes a report and investigators code the phase of flight by hand, like takeoff, enroute, or landing. This project tests whether a model can read the report and pick the phase automatically, so safety analysts can track trends faster.

I'm a private pilot, so I wanted a project that used real aviation data.

## The question

Is a fine-tuned DistilBERT model enough of an improvement over a simple baseline (TF-IDF with logistic regression) to be worth the extra cost and complexity?

## Results

I used 19,847 U.S. airplane accidents. Both models were trained on 2008 to 2021, tuned on 2022 to 2023, and tested once on 1,627 accidents from 2024 to 2025.

| | Baseline | DistilBERT |
|---|---|---|
| Macro F1 | 0.744 | 0.762 |
| Accuracy | 80.4% | 82.1% |
| Model size | 12.5 MB | 268 MB |
| Training time | 44 seconds | 5.6 minutes on a GPU |

**My recommendation is the baseline.** DistilBERT only got 27 more reports right out of 1,627, and the two models were nearly tied on macro F1 for 2025 accidents. That isn't enough to justify a model that's 21 times bigger and harder to explain.

Both models still mislabel about 1 in 5 reports, mostly between neighboring phases like approach and landing. They're useful for looking at trends, but they shouldn't replace an investigator's coding.

## Limitations

- DistilBERT only read the first 256 tokens of each report, while the baseline read the full text. About 29% of the training reports were longer than that, so the comparison isn't completely even.
- I trained DistilBERT once and didn't test whether the difference between the two models is statistically significant.
- I only tested sending low-confidence reports to an analyst with DistilBERT, not with the baseline.

## Files

- `Capstone_NTSB_Phase_of_Flight.ipynb` has the full analysis with all outputs
- `Capstone Report.pdf` is the written report
- `Final Slides - Classifying the Phase of Flight in NTSB Accident Narratives.pdf` is the presentation

## Data

The data is public and comes from the [NTSB aviation accident database](https://data.ntsb.gov/avdata). It isn't included here because of its size. To rebuild the dataset, download `avall.zip`, unzip it, and put `avall.mdb` in the same folder as the notebook. The NTSB updates the database regularly, so newer downloads may give slightly different counts.

## Tools

Python, pandas, scikit-learn, PyTorch, Hugging Face Transformers, and Google Colab

*Final capstone for Natural Language Processing, M.S. in Applied Analytics, Boston College (2026)*
