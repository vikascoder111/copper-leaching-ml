# Copper Leaching ML Project

## Objective
The objective of this project is to predict copper extraction efficiency using machine learning based on process parameters.

## Dataset
The dataset (leaching_data.csv) includes:
- Temperature
- H2SO4 concentration
- H2O2 concentration
- Solid-liquid ratio
- Particle size
- Stirring speed
- Extraction (target)

## Models Used
- Linear Regression
- Decision Tree Regressor
- Random Forest Regressor
- Support Vector Regressor (SVR)

## Best Model
Random Forest Regressor gave the lowest MAE, so it is the best model.

## Optimization
The Random Forest model was used to find the best conditions for maximum extraction.

Optimal Conditions:
- Temperature: 30 C
- H2SO4: 3 mol/L
- H2O2: 2 mL/L
- Solid-liquid ratio: 0.05 g/mL
- Particle size: 100 mesh
- Stirring speed: 400 rpm

Predicted Extraction: ~95.7%

## How to Run

1. Install dependencies:
pip install pandas scikit-learn

2. Run the code:
py copper_leaching_ml.py

## Files Included
- copper_leaching_ml.py
- leaching_data.csv
- output.txt

## Conclusion
Machine learning can accurately predict copper extraction and help find optimal conditions, reducing time and cost.