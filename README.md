# Telecom Churn Prediction Project

## Overview
Comprehensive analysis and prediction of customer churn using machine learning approaches, featuring advanced feature engineering, hyperparameter tuning, and model comparison. This project demonstrates end-to-end machine learning workflow from data preprocessing to model evaluation.

## Getting Started

### Prerequisites
- Python 3.8+
- Jupyter Notebook
- Required packages: pandas, numpy, scikit-learn, matplotlib, seaborn

### Installation
```bash
pip install -r requirements.txt
```

### Usage
```bash
jupyter notebook telecom_churn_prediction_final.ipynb
```

### Complete Analysis
The notebook includes comprehensive analysis with:
- Model training and evaluation
- Split ratio testing (60/40, 70/30, 80/20, 90/10)
- Detailed performance metrics and conclusions

## Results Summary

- **Best Model**: Decision Tree (82% accuracy)
- **Key Improvement**: Feature engineering increased accuracy by ~7%
- **Why Decision Tree**: Captures non-linear relationships and feature interactions effectively

## Key Features
- Advanced feature engineering (age groups, interaction features)
- Cross-validation evaluation
- Model performance comparison
- Comprehensive data analysis and visualization

## Project Structure
```
├── data/
│   └── telecom_churn_dataset.csv    # Dataset
├── telecom_churn_prediction_final.ipynb  # Complete analysis notebook
├── method_analysis.md                # Method analysis documentation
├── requirements.txt                  # Python dependencies
└── README.md                         # This file
```

## Methodology
1. **Data Exploration**: Initial analysis of customer data and churn patterns
2. **Feature Engineering**: Creating derived features (age groups, usage patterns, interactions)
3. **Model Training**: Logistic Regression and Decision Tree with hyperparameter tuning
4. **Evaluation**: Cross-validation and test set performance metrics
5. **Model Selection**: Choosing Decision Tree based on accuracy and interpretability

## Contributors
- medvall
- cktistak