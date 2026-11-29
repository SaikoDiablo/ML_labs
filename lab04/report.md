# Lab 4: Data pipeline and quality

## 1. Goal
The goal of this lab was to build a reproducible, leakage-free data pipeline for the UCI Adult dataset to predict whether income is `>50K` or `<=50K`. I also performed data validation and label-quality checks, engineered derived features, and produced the artifacts needed for one-command reproducibility, including a saved preprocessor, processed-data hash, and data card.

## 2. Method
I loaded the UCI Adult dataset using `fetch_openml(name='adult', version=2, as_frame=True)`. The ingestion step read the raw data without modification and logged 48,842 rows and 15 columns. Validation checks covered schema/types, value ranges (age 17–90, hours-per-week 1–99, capital-gain 0–99999, capital-loss 0–4356), the null policy where `?` means missing, and allowed categories. No rows were silently dropped during validation.

To avoid leakage, I split the data 70/30 with stratification **before** cleaning. The imputer (mode for categorical features, median for numeric features), outlier clipping to the 1st/99th percentile, and duplicate removal were fitted/applied on the training split only; the test set was left untouched. The fitted preprocessor was saved to `results/preprocessor.joblib`.

I engineered two derived features:
- `capital_net = capital-gain - capital-loss`
- `hours_per_age = hours-per-week / (age - 16)`

A LogisticRegression baseline was evaluated with and without these features using accuracy and F1. For label quality, I ran a duplicate-conflict audit by grouping identical feature rows and counting conflicting income labels, and I manually inspected 50 random rows for impossible values.

## 3. Results table or plot

### Ingestion and cleaning

| Step | Result |
|---|---|
| Raw rows | 48,842 |
| Raw columns | 15 |
| Duplicates dropped from train | 24 |
| Outlier bounds (train) | age 17–74, fnlwgt 27,035–509,629, education-num 3–16, capital-gain 0–15,024, capital-loss 0–1,980, hours-per-week 8–80 |

### Baseline with vs. without engineered features

| Setup | Accuracy | F1 |
|---|---:|---:|
| No engineered features | 0.85395 | 0.66010 |
| With engineered features | 0.85778 | 0.66963 |

### Label-quality checks

| Check | Result |
|---|---:|
| Duplicate feature rows with conflicting income | 10 groups |
| Impossible rows in 50-row manual inspection | 0 / 50 |

## 4. Three conclusions
1. **The pipeline preserved data integrity while preventing leakage.** By splitting before cleaning and fitting imputation/clipping/duplicate handling only on the training data, the preprocessing steps used information from the training split without contaminating the test set. Saving the fitted preprocessor also supports reproducible reuse.
2. **The derived features provided a small but measurable improvement.** Adding `capital_net` and `hours_per_age` increased LogisticRegression performance from 0.85395 to 0.85778 accuracy and from 0.66010 to 0.66963 F1, suggesting the engineered features captured useful signal beyond the original inputs.
3. **Data quality checks revealed minor label inconsistency but no obvious impossible values.** The duplicate-conflict audit found 10 groups of identical feature rows with conflicting income labels, which indicates some noise/ambiguity in labels. However, the manual inspection of 50 random rows found 0 impossible values, supporting the overall structural validity of the dataset.
