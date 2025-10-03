from src.data_preparation import DataPreparation
from src.ml_models import ChurnModels
from src.model_evaluation import ModelEvaluator
from sklearn.model_selection import train_test_split

def main():
    print("\n=== Cosmofone Churn Prediction Analysis ===")
    print("Analyzing customer data to predict and prevent churn...")
    
    # Initialize components
    data_prep = DataPreparation()
    evaluator = ModelEvaluator()
    
    # Load and prepare data
    print("\nPreparing data...")
    df = data_prep.load_data('data/customers_clean.csv')
    X, y = data_prep.prepare_data(df)
    
    # Split the data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # Build preprocessor and initialize models
    preprocessor = data_prep.build_preprocessor()
    models = ChurnModels(preprocessor)
    
    print("\nTraining and evaluating models...")
    model_metrics = {}
    
    for model_name in ['logistic_regression', 'decision_tree']:
        print(f"\nAnalyzing {model_name.replace('_', ' ').title()}...")
        
        # Train model
        model = models.train_model(model_name, X_train, y_train)
        
        # Make predictions
        y_pred = models.predict(model_name, X_test)
        y_prob = models.predict_proba(model_name, X_test)
        
        # Compute metrics
        metrics = evaluator.compute_metrics(y_test, y_pred, y_prob)
        model_metrics[model_name] = metrics
        
        # Plot confusion matrix
        evaluator.plot_confusion_matrix(y_test, y_pred, model_name)
        
        # Plot feature importance
        if hasattr(model, 'named_steps'):
            feature_names = (data_prep.numeric_features + 
                           data_prep.categorical_features + 
                           ['age_group_adult', 'age_group_middle', 'age_group_senior'])
            evaluator.plot_feature_importance(
                model.named_steps['classifier'],
                feature_names,
                model_name
            )
    
    print("\nGenerating comparison reports...")
    # Plot ROC curves
    evaluator.plot_roc_curves(model_metrics)
    
    # Compare models
    tech_metrics, business_metrics = evaluator.compare_models(model_metrics)

if __name__ == "__main__":
    main()