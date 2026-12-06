# Evaluating SMS Spam Classifiers Under Distribution Shift: Robustness and Adaptation

**CSCI 3345: Machine Learning | Fall 2026 | Boston College**

**Team 2:** Jacelyn Tay, Rou Jing Chan, Vansh Puri

## Project Overview

Do SMS spam classifiers trained on historical messages still work on messages from a newer, independently collected corpus? We train on the UCI SMS Spam Collection (2011) and evaluate cross-corpus on the non-overlapping part of the Mendeley SMS Phishing Dataset (2022). Three controlled experiments vary the classifier, the feature representation, and the amount of labelled target-corpus data.

## Datasets

Both raw datasets are included in `raw data/`, so no download is needed. Original sources:

1. **UCI SMS Spam Collection** ([source](https://archive.ics.uci.edu/dataset/228/sms+spam+collection)): 5,574 messages, ham/spam. Used for training, validation, and in-domain testing.
2. **Mendeley SMS Phishing Dataset** ([source](https://data.mendeley.com/datasets/f45bkkt8pr/1)): 5,971 messages, ham/spam/smishing. Used for cross-corpus testing and limited-data adaptation.

Labels are harmonized to `0` = ham, `1` = spam or smishing. After deduplication, **84% of Mendeley rows turned out to duplicate UCI messages**. We removed them, leaving 945 non-overlapping Mendeley messages. The cleaned, fixed splits (seed `3345`) are in `cleaned data/` and are used by every experiment:

| Split | Messages | Spam % | Use |
|---|---|---|---|
| UCI train | 3,611 | 12.4 | Fit features and models |
| UCI validation | 774 | 12.4 | Model, hyperparameter, and threshold selection |
| UCI test | 774 | 12.5 | Held-out in-domain test |
| Mendeley adaptation | 472 | 44.5 | Experiment 3 only |
| Mendeley test | 473 | 44.6 | Held-out cross-corpus test |

See `cleaned data/README.md` for details.

## Repository Contents and Responsibilities

| File | Contents | Responsible |
|---|---|---|
| `raw data/`, `cleaned data/` | Raw datasets and the cleaned, deduplicated splits | Jacelyn Tay |
| `Team2_BaselineCheckpoint.ipynb` | Data audit, deduplication, splitting, baseline (logistic regression + binary bag-of-words), majority-class and decision-tree references | Rou Jing Chan, Jacelyn Tay |
| `Team2_BaselineCheckpoint_copy.ipynb` | Backup copy of the baseline notebook (same code) | Jacelyn Tay |
| `Team2_Experiment1.ipynb` | Experiment 1: classifier comparison (logistic regression, KNN, decision tree) | Rou Jing Chan |
| `Team2_Experiment2.ipynb` | Experiment 2: feature comparison (binary BoW, word TF-IDF, character TF-IDF) | Jacelyn Tay |
| `Team2_Experiment3.ipynb` | Experiment 3: limited-data adaptation with Mendeley messages | Vansh Puri |
| `Team2_FinalEvaluation.ipynb` | Final evaluation of all selected models, reproducibility checks, threshold analysis | Vansh Puri |
| `results/` | CSV exports of final-evaluation metrics and bootstrap intervals | Vansh Puri |

All members contribute to the report and presentation.

## Reproducing the Results

Requires Python 3.10+. From the repository root:

```bash
pip install -r requirements.txt
```

Run each notebook top to bottom (in Jupyter, or headless with the commands below). Each notebook reads the data from the repository, so it must be run from the repository root.

```bash
jupyter nbconvert --to notebook --execute --inplace Team2_BaselineCheckpoint.ipynb
jupyter nbconvert --to notebook --execute --inplace Team2_Experiment1.ipynb
jupyter nbconvert --to notebook --execute --inplace Team2_Experiment2.ipynb
jupyter nbconvert --to notebook --execute --inplace Team2_Experiment3.ipynb
jupyter nbconvert --to notebook --execute --inplace Team2_FinalEvaluation.ipynb
```

`Team2_FinalEvaluation.ipynb` alone reproduces every headline number. It refits all selected models, asserts that the Experiment 1-3 results reproduce, and writes `results/final_evaluation_results.csv` and `results/final_evaluation_intervals.csv`. Each notebook takes a few minutes on a laptop; no GPU is needed.

## Evaluation Protocol

- **Primary metric:** Average Precision (AP). Because spam prevalence differs (12.5% vs 44.6%), we also report normalized AP = (AP − prevalence) / (1 − prevalence).
- **Secondary metrics:** precision, recall, F1, false-positive rate at the default 0.5 threshold.
- **Selection:** every hyperparameter and configuration is chosen on UCI validation AP, with an equal budget of six candidates per family. Test sets are used only to evaluate selected configurations.
- **Uncertainty:** 1,000-resample stratified bootstrap 95% confidence intervals, paired when comparing models on the same messages.

## Main Results

Held-out test results at the 0.5 threshold (full tables in `Team2_FinalEvaluation.ipynb`):

| Stage | Model | UCI norm. AP | Mendeley norm. AP | UCI recall | Mendeley recall | Mendeley F1 | Mendeley FPR |
|---|---|---|---|---|---|---|---|
| Baseline | LR (C=1) + binary BoW | 0.970 | 0.947 | 0.876 | 0.725 | 0.838 | 0.004 |
| Exp 1 | LR (C=10) + binary BoW | 0.972 | 0.957 | 0.897 | 0.749 | 0.854 | 0.004 |
| Exp 1 | KNN (k=45) + binary BoW | 0.964 | 0.952 | 0.711 | 0.545 | 0.706 | 0.000 |
| Exp 1 | Decision tree (depth 8) + binary BoW | 0.760 | 0.730 | 0.856 | 0.706 | 0.805 | 0.038 |
| Exp 2 | LR + word TF-IDF | 0.975 | 0.972 | 0.907 | 0.725 | 0.838 | 0.004 |
| Exp 2 | LR + character TF-IDF | 0.983 | 0.981 | 0.887 | 0.701 | 0.822 | 0.004 |
| Exp 3 | LR + character TF-IDF + 472 Mendeley messages | 0.985 | 0.994 | 0.918 | 0.877 | 0.930 | 0.008 |

Key findings:

1. **Ranking transfers, decisions do not.** UCI-trained models keep normalized AP within about 0.01-0.03 on Mendeley, but recall at 0.5 drops by about 15-19 points.
2. **Classifier choice (Exp 1):** logistic regression is most reliable; KNN ranks well but has the lowest recall; decision trees rank poorly.
3. **Features (Exp 2):** character TF-IDF gives the best and most shift-robust ranking, because subword fragments still match unseen or altered words, but it does not raise recall at 0.5.
4. **Threshold (final evaluation):** a threshold tuned on UCI validation barely changes Mendeley recall for logistic regression.
5. **Adaptation (Exp 3):** adding labelled Mendeley messages is the effective fix. Recall rises with every increment (0.70 → 0.88 with all 472), with no loss of in-domain performance.

## Limitations

- After overlap removal only 945 Mendeley messages remain, so the cross-corpus test set is small (473); see the confidence intervals.
- The corpora differ in class balance; normalized AP mitigates but does not remove prevalence effects.
- Publication dates do not match message collection dates, so this is a cross-corpus shift, not a strictly temporal one.
- In Experiment 3, added Mendeley data also raises the training spam rate (12.4% → 16.1%), which partly confounds the vocabulary effect.
- The SmishTank dataset named in the proposal as a supplementary test set was not used: it contains only smishing messages, so it supports recall but no ranking, precision, or false-positive metrics.

## AI Assistance

`Team2_Experiment3.ipynb`, `Team2_FinalEvaluation.ipynb`, and this README were drafted with help from Claude Code (Anthropic). The team reviewed the code and verified that the notebooks execute and that the reported numbers reproduce.
