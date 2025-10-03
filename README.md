# Rise of the Machines

## Overview
This project implements a machine learning solution for predicting customer churn at Cosmofone. It uses advanced data analysis and machine learning techniques to identify customers at risk of churning, enabling proactive retention strategies.

## Features
- Data validation and quality checks
- Feature engineering and preprocessing
- Multiple model implementations (Logistic Regression, Decision Tree)
- Model evaluation with business metrics
- CLI interface for easy model training and prediction
- Comprehensive logging system
- Configuration management
- Interactive notebooks for experimentation

## Project Structure
```
data-ai-week-3/
├── config/                 # Configuration files
│   └── default.yml        # Default configuration
├── data/                  # Data files
│   └── customers_clean.csv
├── src/                 # Source code
│   ├── data_preparation.py
│   ├── data_validation.py
│   ├── ml_models.py
│   ├── model_evaluation.py
│   └── utils/
│       └── logging_utils.py
├── cli.py              # Command-line interface
└── requirements.txt    # Project dependencies
```

## Installation

1. Create a virtual environment:
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

## Usage

### Command Line Interface

1. Train a model:
```bash
python cli.py train --data data/customers_clean.csv --model-type logistic_regression
```

2. Make predictions:
```bash
python cli.py predict --model-path models/logistic_regression.joblib --data new_customers.csv
```

### Python API

```python
from src.data_preparation import DataPreparation
from src.ml_models import ChurnModels
from src.model_evaluation import ModelEvaluator

# Prepare data
data_prep = DataPreparation()
X, y = data_prep.prepare_data(df)

# Train model
models = ChurnModels(data_prep.build_preprocessor())
model = models.train_model('logistic_regression', X_train, y_train)

# Evaluate
evaluator = ModelEvaluator()
metrics = evaluator.compute_metrics(y_test, y_pred)
```

## Configuration

The project uses YAML configuration files in the `config/` directory. Key configurations include:

- Model parameters
- Feature engineering settings
- Business metrics parameters
- Logging configuration

Example configuration:
```yaml
models:
  logistic_regression:
    random_state: 42
    max_iter: 1000
    class_weight: 'balanced'
```

## Data Validation

The project includes comprehensive data validation:

- Required column checks
- Data type validation
- Quality checks (nulls, duplicates, ranges)
- Detailed validation reporting

## Logging

Logging is configured for both file and console output:

- Model training events
- Prediction events
- Data validation results
- Error tracking

## Development

### Code Style
The project follows PEP 8 style guide. Format code using:
```bash
black src/
```

## Business Impact

The models provide:
- Churn risk identification
- Revenue impact analysis
- Cost-benefit analysis of retention actions
- ROI calculations for retention programs

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Run tests
5. Submit a pull request

## License

This project is licensed under the GNU GPL v3 License - see the LICENSE file for details.
