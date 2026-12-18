# PulseCare Patient Monitoring - Baseline Predictive Models (Lesson 8)

AIM 401 - Python Programming for Data Science

- `pulsecare_baseline_models.py` - modular script: loads the data, encodes `Target_Alert`, splits and scales, fits the Logistic Regression and Linear Regression models, prints the metrics and saves two PNG charts to `figures/`
- `Lesson8_Individual_Assignment.ipynb` - fully executed notebook with inline charts
- `Week_8_Individual_Assignment_Report.docx` - report with code, output renderings and APA 7 references

Run: place `Synthetic_patient-HealthCare-Monitoring_dataset.csv` in the same folder, then
`pip install pandas numpy matplotlib seaborn scikit-learn` and `python pulsecare_baseline_models.py`.

Results (test set, 12,000 rows): classifier accuracy 0.595 (majority baseline 0.619); regression R² 0.455, MSE 395.25.
