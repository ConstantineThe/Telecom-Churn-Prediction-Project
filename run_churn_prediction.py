#!/usr/bin/env python3
"""
Automated churn prediction pipeline using telecom_churn_dataset.csv
"""
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import classification_report, confusion_matrix
import argparse


def load_and_prepare_data(csv_path):
    df = pd.read_csv(csv_path)
    # Encode categorical variables
    le = LabelEncoder()
    df['plan_type'] = le.fit_transform(df['plan_type'])
    df['region'] = le.fit_transform(df['region'])
    # Drop customer_id
    df.drop(columns=['customer_id'], inplace=True)
    return df

def train_and_evaluate(df, model_type='logreg'):
    X = df.drop('churn', axis=1)
    y = df['churn']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    if model_type == 'tree':
        model = DecisionTreeClassifier(random_state=42)
    else:
        model = LogisticRegression(max_iter=1000, random_state=42)
    model.fit(X_train_scaled, y_train)
    y_pred = model.predict(X_test_scaled)
    print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))
    print("\nClassification Report:\n", classification_report(y_test, y_pred))
    return model

def main():
    parser = argparse.ArgumentParser(description='Run churn prediction pipeline.')
    parser.add_argument('--csv', type=str, default='data/telecom_churn_dataset.csv', help='Path to CSV data file')
    parser.add_argument('--model', type=str, choices=['logreg', 'tree'], default='logreg', help='Model type')
    args = parser.parse_args()
    print(f"Loading data from {args.csv} ...")
    df = load_and_prepare_data(args.csv)
    print(f"Data shape: {df.shape}")
    print("Training and evaluating model ...")
    train_and_evaluate(df, model_type=args.model)

if __name__ == '__main__':
    main()
