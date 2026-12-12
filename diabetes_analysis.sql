-- Diabetes Data Exploration and Prediction
-- SQL Server: create database DiabetesDB, then import dataset/diabetes.csv
-- into dbo.DiabetesPatients using SSMS Import Flat File.
-- Ensure column names match the CSV headers.

SELECT*
FROM dbo.DiabetesPatients

-- 1. Total records
SELECT COUNT(*) AS TotalRecords FROM dbo.DiabetesPatients;

-- 2. Outcome distribution
SELECT Outcome, COUNT(*) AS PatientCount
FROM dbo.DiabetesPatients
GROUP BY Outcome
ORDER BY Outcome;

-- 3. Diabetes percentage
SELECT
    CAST(100.0 * SUM(CASE WHEN Outcome = 1 THEN 1 ELSE 0 END) / COUNT(*) AS DECIMAL(5,2))
      AS DiabetesPercentage
FROM dbo.DiabetesPatients;

-- 4. Average measurements by outcome
SELECT Outcome,
       AVG(CAST(Glucose AS FLOAT)) AS AvgGlucose,
       AVG(CAST(BloodPressure AS FLOAT)) AS AvgBloodPressure,
       AVG(CAST(BMI AS FLOAT)) AS AvgBMI,
       AVG(CAST(Age AS FLOAT)) AS AvgAge
FROM dbo.DiabetesPatients
GROUP BY Outcome;

-- 5. Age group analysis
SELECT CASE
         WHEN Age < 30 THEN 'Under 30'
         WHEN Age < 40 THEN '30-39'
         WHEN Age < 50 THEN '40-49'
         ELSE '50 and above'
       END AS AgeGroup,
       COUNT(*) AS PatientCount,
       SUM(CASE WHEN Outcome = 1 THEN 1 ELSE 0 END) AS DiabetesCases
FROM dbo.DiabetesPatients
GROUP BY CASE
         WHEN Age < 30 THEN 'Under 30'
         WHEN Age < 40 THEN '30-39'
         WHEN Age < 50 THEN '40-49'
         ELSE '50 and above'
       END
ORDER BY MIN(Age);

-- 6. Average glucose by outcome
SELECT Outcome, AVG(CAST(Glucose AS FLOAT)) AS AverageGlucose
FROM dbo.DiabetesPatients
GROUP BY Outcome;

-- 7. High glucose records (descriptive threshold only, not diagnosis)
SELECT COUNT(*) AS RecordsWithGlucoseAtLeast140
FROM dbo.DiabetesPatients
WHERE Glucose >= 140;

-- 8. BMI group counts
SELECT CASE
         WHEN BMI < 18.5 THEN 'Underweight'
         WHEN BMI < 25 THEN 'Normal range'
         WHEN BMI < 30 THEN 'Overweight'
         ELSE 'Obesity range'
       END AS BMIGroup,
       COUNT(*) AS PatientCount
FROM dbo.DiabetesPatients
WHERE BMI IS NOT NULL
GROUP BY CASE
         WHEN BMI < 18.5 THEN 'Underweight'
         WHEN BMI < 25 THEN 'Normal range'
         WHEN BMI < 30 THEN 'Overweight'
         ELSE 'Obesity range'
       END;

-- Note: zeros in Glucose, BloodPressure, SkinThickness, Insulin and BMI
-- are commonly treated as missing placeholders in this dataset.
-- Do not interpret these exploratory summaries as clinical advice.
