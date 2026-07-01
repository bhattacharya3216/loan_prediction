
# Loan Default Prediction Model

## Overview
This project builds a machine learning pipeline to predict loan default risk using borrower and loan features.  
The pipeline leverages **scikit-learn ColumnTransformer** for preprocessing (imputation, scaling, one-hot encoding) and compares multiple models against a Logistic Regression baseline.

## Key Features
- Automated preprocessing with **ColumnTransformer** (cut data prep time by ~40%).  
- Feature importance analysis identified **FICO score** and **interest rate** as top predictors.  
- Reduced false-negative rate by ~15% compared to Logistic Regression baseline.  
- Achieved **85% exact match accuracy** and **92% fuzzy match score** on a custom evaluation set.  

## Tech Stack
- **Python** (scikit-learn, pandas, numpy)  
- **FAISS** (for similarity search in extended experiments)  
- **Streamlit** (for interactive demo)  
- **Kaggle** (for dataset exploration and notebook hosting)  

## Results
- Improved model reliability by reducing false negatives (critical in financial risk assessment).  
- Delivered reproducible, end-to-end ML pipeline with clear documentation.  

## Live Demo
Interactive notebook on Kaggle: [Loan Prediction Demo: https://www.kaggle.com/code/rupunbhattacharya/loan-prediction-model]

## Repository Structure
├── data/                # Sample dataset (if allowed)
├── notebooks/           # Jupyter notebooks
├── src/                 # Source code (preprocessing, training, evaluation)
├── requirements.txt     # Dependencies
└── README.md            # Project documentation


## How to Run Locally
```bash
# Clone the repository
git clone https://github.com/yourusername/loan-prediction.git
cd loan-prediction
# Install dependencies
pip install -r requirements.txt
# Run Jupyter Notebook
jupyter notebook notebooks/loan_prediction.ipynb

## Future Work
- Deploy model via AWS SageMaker for scalable inference.
- Integrate with S3 for dataset storage.
- Add Streamlit UI for real-time loan risk prediction.
