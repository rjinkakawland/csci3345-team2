# Cleaned data splits

These files reproduce the cleaned, deduplicated, non-overlapping splits created in `Team2_BaselineCheckpoint_copy.ipynb` with random seed `3345`.

## Label definitions

- `0` = ham (legitimate SMS)
- `1` = spam or smishing

Every dataset CSV contains two columns: `label` and `text`. The internal `text_key` column used only for duplicate and overlap detection is intentionally omitted.

## Files

- `uci_train_70_percent.csv`: UCI training set (3,611 messages). Use this set to fit preprocessing and models.
- `uci_validation_15_percent.csv`: UCI validation set (774 messages). Use this set for model selection and validation evaluation.
- `uci_test_15_percent.csv`: held-out UCI in-domain test set (774 messages). Reserve for final evaluation.
- `mendeley_adaptation_50_percent.csv`: adaptation half of the cleaned, non-overlapping Mendeley data (472 messages: 262 ham and 210 spam/smishing).
- `mendeley_cross_corpus_test_50_percent.csv`: held-out cross-corpus test half of the cleaned, non-overlapping Mendeley data (473 messages). Reserve for final evaluation.
- `split_summary.csv`: row counts, class counts, positive percentages, source datasets, and intended purposes for all splits.

The UCI data was deduplicated before splitting. Mendeley was deduplicated and all messages overlapping with UCI were removed before its adaptation/test split.
