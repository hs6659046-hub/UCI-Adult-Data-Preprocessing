# Data Documentation

## Dataset identity
- Name: Adult / Census Income
- Publisher: UCI Machine Learning Repository
- Dataset ID: 2
- DOI: 10.24432/C5XW20
- Original purpose: classify whether a person's annual income exceeds $50,000.
- Original size: 48,842 instances and 14 features (as documented by UCI).
- Data origin: extraction from the 1994 US Census database.

## Main attributes
| Attribute | Meaning |
|---|---|
| age | Age of individual |
| workclass | Employment sector |
| fnlwgt | Census final sampling weight |
| education | Highest education category |
| education_num | Numeric education level |
| marital_status | Marital status |
| occupation | Occupation category |
| relationship | Household relationship |
| race | Race category in source data |
| sex | Sex category in source data |
| capital_gain | Capital gains |
| capital_loss | Capital losses |
| hours_per_week | Hours worked per week |
| native_country | Country of origin |
| income | Target class: <=50K or >50K |

## Quality issues and treatment
- Missing values: UCI uses `?` for missing categorical entries. The script converts these to nulls, then imputes categorical fields with their mode and numeric fields with their median.
- Duplicates: exact duplicate rows are counted and removed.
- Data types: numeric columns are explicitly converted using numeric coercion.
- Outliers: IQR bounds are calculated for age, fnlwgt and hours_per_week. Extreme values are capped to the calculated bounds, and records are retained.
- Categorical whitespace: leading/trailing spaces are stripped.
- Target labels: trailing period characters are removed to standardize labels across UCI train/test source files.

## Engineered features
- `age_group`: age bands.
- `work_hours_category`: weekly work-hour bands.
- `net_capital`: capital_gain minus capital_loss.
- `has_capital_activity`: 1 if capital gain or loss is positive, otherwise 0.

## Reproducibility
Run `python preprocessing.py` after installing `requirements.txt`. The script creates `data/raw_dataset.csv`, `data/clean_dataset.csv`, and output quality evidence. Actual counts and missing-value totals are recorded in `outputs/preprocessing_report.txt`.

## Ethical and usage note
The dataset includes demographic attributes and historical US census information. It may contain societal biases and should not be used to make consequential decisions about individuals. The target is historical income category, not a measure of personal worth or capability.

## Reference
Becker, B. & Kohavi, R. (1996). Adult [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5XW20. License: CC BY 4.0.
