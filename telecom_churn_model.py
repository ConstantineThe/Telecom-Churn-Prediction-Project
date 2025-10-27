#!/usr/bin/env python3
"""
Improved churn prediction with hyperparameter tuning, feature engineering, and cross-validation
"""
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import argparse

def load_and_engineer_data(csv_path):
    df = pd.read_csv(csv_path)

    # Drop customer_id
    df.drop(columns=['customer_id'], inplace=True)

    # Feature engineering
    # Age groups
    df['age_group'] = pd.cut(df['age'], bins=[0, 25, 45, 65, 100], labels=['young', 'adult', 'middle', 'senior'])

    # Heavy data user
    df['heavy_data_user'] = (df['avg_data_gb'] > df['avg_data_gb'].median()).astype(int)

    # Interaction features
    df['support_x_unpaid'] = df['support_tickets'] * df['unpaid_bills']
    df['data_x_support'] = df['avg_data_gb'] * df['support_tickets']

    # Encode categorical variables
    le = LabelEncoder()
    df['plan_type'] = le.fit_transform(df['plan_type'])
    df['region'] = le.fit_transform(df['region'])
    df['age_group'] = le.fit_transform(df['age_group'])

    return df

def train_improved_models(df, test_size=0.2):
    X = df.drop('churn', axis=1)
    y = df['churn']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, stratify=y, random_state=42)

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    models = {
        'LogisticRegression': LogisticRegression(random_state=42),
        'DecisionTree': DecisionTreeClassifier(random_state=42)
    }

    # Hyperparameter grids
    param_grids = {
        'LogisticRegression': {'C': [0.1, 1, 10], 'max_iter': [1000, 2000]},
        'DecisionTree': {'max_depth': [3, 5, 7, None], 'min_samples_split': [2, 5, 10]}
    }

    results = {}

    for name, model in models.items():
        print(f"\nTraining {name}...")

        # Grid search
        grid_search = GridSearchCV(model, param_grids[name], cv=5, scoring='accuracy')
        grid_search.fit(X_train_scaled, y_train)

        best_model = grid_search.best_estimator_
        print(f"Best params: {grid_search.best_params_}")

        # Cross-validation scores
        cv_scores = cross_val_score(best_model, X_train_scaled, y_train, cv=5)
        print(f"CV Accuracy: {cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})")

        # Test predictions
        y_pred = best_model.predict(X_test_scaled)
        acc = accuracy_score(y_test, y_pred)
        print(f"Test Accuracy: {acc:.4f}")
        print("Confusion Matrix:")
        print(confusion_matrix(y_test, y_pred))
        print("\nClassification Report:")
        print(classification_report(y_test, y_pred))

        results[name] = {
            'model': best_model,
            'cv_mean': cv_scores.mean(),
            'cv_std': cv_scores.std(),
            'test_acc': acc,
            'best_params': grid_search.best_params_
        }

    return results

def main():
    parser = argparse.ArgumentParser(description='Run improved churn prediction.')
    parser.add_argument('--csv', type=str, default='data/telecom_churn_dataset.csv', help='Path to CSV data file')
    parser.add_argument('--test-size', type=float, default=0.2, help='Test size ratio')
    args = parser.parse_args()

    print(f"Loading data from {args.csv} ...")
    df = load_and_engineer_data(args.csv)
    print(f"Data shape after engineering: {df.shape}")
    print("Columns:", list(df.columns))

    results = train_improved_models(df, test_size=args.test_size)

    print("\n" + "="*50)
    print("MODEL COMPARISON")
    print("="*50)
    for name, res in results.items():
        print(f"{name}:")
        print(f"  CV Accuracy: {res['cv_mean']:.4f} (+/- {res['cv_std'] * 2:.4f})")
        print(f"  Test Accuracy: {res['test_acc']:.4f}")
        print(f"  Best params: {res['best_params']}")
        print()

if __name__ == '__main__':
    main()