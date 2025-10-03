import click
import pandas as pd
from src.data_preparation import DataPreparation
from src.ml_models import ChurnModels
from src.model_evaluation import ModelEvaluator
from src.data_validation import DataValidator
from src.utils.logging_utils import setup_logging, load_config, ModelLogger
from sklearn.model_selection import train_test_split

@click.group()
def cli():
    """Cosmofone Churn Prediction CLI"""
    pass

@cli.command()
@click.option('--config', default='config/default.yml', help='Path to configuration file')
@click.option('--data', required=True, help='Path to input data CSV file')
@click.option('--model-type', type=click.Choice(['logistic_regression', 'decision_tree']), 
              default='logistic_regression', help='Type of model to train')
@click.option('--output', default='models', help='Directory to save trained model')
def train(config, data, model_type, output):
    """Train a churn prediction model."""
    # Load configuration and setup logging
    config_dict = load_config(config)
    setup_logging(config_dict)
    logger = ModelLogger(model_type)
    
    try:
        # Load and validate data
        df = pd.read_csv(data)
        validator = DataValidator(config_dict)
        is_valid, messages = validator.validate_data(df)
        logger.log_validation_results(is_valid, messages)
        
        if not is_valid:
            raise click.ClickException("Data validation failed")
        
        # Generate data quality report
        quality_report = validator.generate_data_quality_report(df)
        click.echo("Data Quality Report:")
        click.echo(quality_report)
        
        # Prepare data
        data_prep = DataPreparation()
        X, y = data_prep.prepare_data(df)
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        # Train model
        preprocessor = data_prep.build_preprocessor()
        models = ChurnModels(preprocessor, config_dict['models'])
        logger.log_training_start(X_train.shape)
        
        model = models.train_model(model_type, X_train, y_train)
        
        # Evaluate model
        evaluator = ModelEvaluator()
        y_pred = models.predict(model_type, X_test)
        metrics = evaluator.compute_metrics(y_test, y_pred)
        logger.log_training_end(metrics)
        
        # Save model
        models.save_model(model_type, f"{output}/{model_type}.joblib")
        click.echo(f"Model saved to {output}/{model_type}.joblib")
        click.echo("\nModel Performance:")
        click.echo(metrics)
        
    except Exception as e:
        logger.log_error(e)
        raise click.ClickException(str(e))

@cli.command()
@click.option('--config', default='config/default.yml', help='Path to configuration file')
@click.option('--model-path', required=True, help='Path to trained model file')
@click.option('--data', required=True, help='Path to input data CSV file')
@click.option('--output', default='predictions.csv', help='Path to save predictions')
def predict(config, model_path, data, output):
    """Make predictions using a trained model."""
    # Load configuration and setup logging
    config_dict = load_config(config)
    setup_logging(config_dict)
    logger = ModelLogger("prediction")
    
    try:
        # Load and validate data
        df = pd.read_csv(data)
        validator = DataValidator(config_dict)
        is_valid, messages = validator.validate_data(df)
        logger.log_validation_results(is_valid, messages)
        
        if not is_valid:
            raise click.ClickException("Data validation failed")
        
        # Prepare data
        data_prep = DataPreparation()
        X, _ = data_prep.prepare_data(df)
        
        # Load model and make predictions
        preprocessor = data_prep.build_preprocessor()
        models = ChurnModels(preprocessor)
        models.load_model('prediction_model', model_path)
        
        predictions = models.predict('prediction_model', X)
        probabilities = models.predict_proba('prediction_model', X)
        
        # Save predictions
        results = pd.DataFrame({
            'customer_id': df['customer_id'],
            'churn_prediction': predictions,
            'churn_probability': probabilities[:, 1]
        })
        results.to_csv(output, index=False)
        
        logger.log_prediction(X.shape, len(predictions))
        click.echo(f"Predictions saved to {output}")
        
    except Exception as e:
        logger.log_error(e)
        raise click.ClickException(str(e))

if __name__ == '__main__':
    cli()