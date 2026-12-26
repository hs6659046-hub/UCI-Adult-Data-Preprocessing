# Task 2: Data Collection & Preprocessing

## Project
**Real-World Census Income Dataset Collection and Preprocessing**

This repository downloads and preprocesses the UCI Adult (Census Income) dataset. The dataset contains 48,842 instances and 14 original features according to the UCI Machine Learning Repository.

## Dataset source
- UCI Machine Learning Repository: https://archive.ics.uci.edu/dataset/2/adult
- Dataset DOI: https://doi.org/10.24432/C5XW20
- Original task: predict whether annual income exceeds $50,000.
- License: CC BY 4.0. Please retain attribution to Becker and Kohavi (1996).

## Repository structure
```text
Task2_UCI_Adult_Preprocessing/
├── data/
│   ├── raw_dataset.csv          # generated after running script
│   └── clean_dataset.csv        # generated after running script
├── docs/
│   └── data_documentation.md
├── outputs/
│   ├── preprocessing_report.txt # generated after running script
│   ├── missing_values_before.png
│   └── target_distribution.png
├── preprocessing.py
├── requirements.txt
└── README.md
```

## Setup and execution
1. Install Python 3.10 or newer.
2. Open a terminal in this folder.
3. Create/activate a virtual environment (recommended).
4. Install dependencies:
   `pip install -r requirements.txt`
5. Run:
   `python preprocessing.py`

The script fetches dataset ID 2 from UCI using `ucimlrepo`. An internet connection is required for the first download. It writes the raw and cleaned CSV files and evidence outputs.

## Preprocessing pipeline
1. Retrieve official UCI dataset and combine features and target.
2. Save a raw copy before transformations.
3. Trim whitespace and convert `?` markers to missing values.
4. Standardize the target labels.
5. Convert numeric fields to numeric data types.
6. Detect and remove exact duplicate rows.
7. Impute numeric missing values with medians and categorical missing values with modes.
8. Create `age_group`, `work_hours_category`, `net_capital`, and `has_capital_activity`.
9. Detect outliers with the IQR rule for selected continuous columns; cap extreme values rather than deleting records.
10. Export cleaned CSV, a text report, and charts.

## Important notes
- The script prints actual row counts and quality results from the downloaded data. Do not invent or manually alter those results.
- Outlier capping is applied only to `age`, `fnlwgt`, and `hours_per_week`. Capital gain/loss are highly skewed and are retained as supplied.
- The `education` and `education_num` fields are both retained because they represent categorical and numeric education information.
- This is a data-preparation project, not a validated income prediction model.
- The raw data file is generated locally and is not included in the starter ZIP.

## Deliverables for internship submission
- Public GitHub repository containing this project.
- `data/clean_dataset.csv` after running the script.
- `preprocessing.py` and optionally a Jupyter notebook.
- `docs/data_documentation.md`.
- `outputs/` report and charts as evidence.
- Add a screenshot of the successful terminal output to `outputs/` before submission.

## Citation
Becker, B. & Kohavi, R. (1996). Adult [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5XW20.
