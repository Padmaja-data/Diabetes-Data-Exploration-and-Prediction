# Diabetes Data Exploration and Prediction

## Project objective
Explore the Pima Indians Diabetes dataset and build baseline classification models for educational analysis.

## Dataset
Download the CSV from:
https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.data.csv

Save it as `dataset/diabetes.csv`. The original file is headerless; the Python script detects this and assigns column names.

The dataset contains 768 records and 8 input measurements plus the `Outcome` target (0 = tested negative, 1 = tested positive). It is a historical dataset of women aged 21+ from the Pima Indian community. It is not representative of the general population. This limitation must be stated in any presentation or interview.

## Tools
- Python: Pandas, NumPy, Matplotlib, Seaborn, scikit-learn
- Jupyter Notebook (optional; main runnable code is in `src/diabetes_analysis.py`)
- SQL Server Management Studio
- Power BI (dashboard to be created after analysis)
- GitHub

## Setup
```bash
py -3.11 -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Run
```bash
python src/diabetes_analysis.py
```

Outputs are written to `outputs/`: cleaned CSV, EDA charts, model comparison, confusion matrix, ROC curve, and test-set predictions.

## SQL
Create `DiabetesDB` in SQL Server, import `dataset/diabetes.csv` into `dbo.DiabetesPatients`, then run `sql/diabetes_analysis.sql`.

## Power BI
Connect to the SQL Server table or `outputs/diabetes_cleaned.csv`. Suggested visuals:
- KPI cards: total records, positive outcomes, positive outcome percentage, average glucose
- Donut: outcome distribution
- Bar: diabetes cases by age group
- Column: average glucose by outcome
- Scatter: BMI vs glucose, coloured by outcome

## Important limitations and responsible use
This dataset is small, historical, and population-specific. Some zero values in Glucose, BloodPressure, SkinThickness, Insulin and BMI are commonly treated as missing placeholders; the script converts these to missing values and imputes within each model pipeline. The model is for learning only, not diagnosis, screening decisions, treatment, or clinical use. Do not claim that model accuracy makes it medically reliable.
