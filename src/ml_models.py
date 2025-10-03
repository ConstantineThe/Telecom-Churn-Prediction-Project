from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.pipeline import Pipeline
from sklearn.model_selection import cross_val_score
import joblib
import os
import numpy as np
from typing import Dict, Any, Union, List

class ChurnModels:
    """A class to manage churn prediction models.
    
    This class handles the creation, training, and prediction of multiple models
    for churn prediction. It includes both Logistic Regression and Decision Tree
    models with configurable parameters.
    
    Attributes:
        preprocessor: A sklearn preprocessor pipeline
        models (dict): Dictionary containing the trained models
        model_params (dict): Dictionary containing model parameters
    """
    
    def __init__(self, preprocessor, model_params: Dict[str, Dict[str, Any]] = None):
        """Initialize models with preprocessing pipeline and optional parameters.
        
        Args:
            preprocessor: sklearn preprocessor pipeline
            model_params (dict, optional): Parameters for each model.
                Format: {'model_name': {'param1': value1, ...}}
        """
        self.preprocessor = preprocessor
        self.model_params = model_params or {
            'logistic_regression': {'random_state': 42, 'max_iter': 1000},
            'decision_tree': {'random_state': 42, 'max_depth': 5}
        }
        self.models = {
            'logistic_regression': self._create_logistic_regression(),
            'decision_tree': self._create_decision_tree()
        }

    def _create_logistic_regression(self) -> Pipeline:
        """Create Logistic Regression pipeline with configured parameters.
        
        Returns:
            Pipeline: A sklearn pipeline with preprocessor and LogisticRegression
        """
        return Pipeline([
            ('preprocessor', self.preprocessor),
            ('classifier', LogisticRegression(**self.model_params['logistic_regression']))
        ])

    def _create_decision_tree(self) -> Pipeline:
        """Create Decision Tree pipeline with configured parameters.
        
        Returns:
            Pipeline: A sklearn pipeline with preprocessor and DecisionTreeClassifier
        """
        return Pipeline([
            ('preprocessor', self.preprocessor),
            ('classifier', DecisionTreeClassifier(**self.model_params['decision_tree']))
        ])

    def train_model(self, model_name: str, X_train: np.ndarray, y_train: np.ndarray,
                   cv: int = None) -> Union[Pipeline, List[float]]:
        """Train a specific model with optional cross-validation.
        
        Args:
            model_name: Name of the model to train ('logistic_regression' or 'decision_tree')
            X_train: Training features
            y_train: Training labels
            cv: Number of cross-validation folds (if None, no cross-validation)
        
        Returns:
            Union[Pipeline, List[float]]: Trained model or cross-validation scores
            
        Raises:
            ValueError: If model_name is not recognized
            TypeError: If input types are incorrect
        """
        if not isinstance(model_name, str):
            raise TypeError("model_name must be a string")
        if model_name not in self.models:
            raise ValueError(f"Model {model_name} not found. Available models: {list(self.models.keys())}")
        
        if cv is not None:
            scores = cross_val_score(self.models[model_name], X_train, y_train, cv=cv)
            return scores.tolist()
        
        self.models[model_name].fit(X_train, y_train)
        return self.models[model_name]

    def predict(self, model_name: str, X: np.ndarray) -> np.ndarray:
        """Make predictions using a specific model.
        
        Args:
            model_name: Name of the model to use
            X: Features to predict on
            
        Returns:
            np.ndarray: Predicted labels
            
        Raises:
            ValueError: If model is not trained or not found
        """
        if model_name not in self.models:
            raise ValueError(f"Model {model_name} not found")
        
        if not hasattr(self.models[model_name], 'classes_'):
            raise ValueError(f"Model {model_name} is not trained yet")
        
        return self.models[model_name].predict(X)

    def predict_proba(self, model_name: str, X: np.ndarray) -> np.ndarray:
        """Get probability predictions using a specific model.
        
        Args:
            model_name: Name of the model to use
            X: Features to predict on
            
        Returns:
            np.ndarray: Probability predictions for each class
            
        Raises:
            ValueError: If model is not trained or not found
        """
        if model_name not in self.models:
            raise ValueError(f"Model {model_name} not found")
        
        if not hasattr(self.models[model_name], 'classes_'):
            raise ValueError(f"Model {model_name} is not trained yet")
        
        return self.models[model_name].predict_proba(X)

    def save_model(self, model_name: str, filepath: str) -> None:
        """Save a trained model to disk.
        
        Args:
            model_name: Name of the model to save
            filepath: Path where to save the model
            
        Raises:
            ValueError: If model is not trained or not found
        """
        if model_name not in self.models:
            raise ValueError(f"Model {model_name} not found")
        
        if not hasattr(self.models[model_name], 'classes_'):
            raise ValueError(f"Model {model_name} is not trained yet")
        
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        joblib.dump(self.models[model_name], filepath)

    def load_model(self, model_name: str, filepath: str) -> None:
        """Load a trained model from disk.
        
        Args:
            model_name: Name to assign to the loaded model
            filepath: Path to the saved model
            
        Raises:
            FileNotFoundError: If model file doesn't exist
        """
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"No model found at {filepath}")
        
        self.models[model_name] = joblib.load(filepath)