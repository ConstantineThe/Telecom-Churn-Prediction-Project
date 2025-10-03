import pandas as pd
import numpy as np
from typing import Dict, List, Tuple
import logging

logger = logging.getLogger(__name__)

class DataValidator:
    """Validates and checks quality of input data for churn prediction."""
    
    def __init__(self, config: Dict):
        """Initialize validator with configuration.
        
        Args:
            config: Configuration dictionary containing data validation rules
        """
        self.config = config
        self.required_columns = (
            config['features']['categorical_features'] +
            config['features']['numeric_features']
        )

    def validate_data(self, df: pd.DataFrame) -> Tuple[bool, List[str]]:
        """Validate input dataframe for required features and data quality.
        
        Args:
            df: Input dataframe to validate
            
        Returns:
            Tuple of (is_valid, list of validation messages)
        """
        messages = []
        is_valid = True
        
        # Check required columns
        missing_cols = set(self.required_columns) - set(df.columns)
        if missing_cols:
            is_valid = False
            msg = f"Missing required columns: {missing_cols}"
            messages.append(msg)
            logger.error(msg)
        
        # Check for null values
        null_counts = df[self.required_columns].isnull().sum()
        cols_with_nulls = null_counts[null_counts > 0]
        if not cols_with_nulls.empty:
            is_valid = False
            msg = f"Columns with null values: {cols_with_nulls.to_dict()}"
            messages.append(msg)
            logger.error(msg)
        
        # Validate numeric columns
        numeric_cols = self.config['features']['numeric_features']
        for col in numeric_cols:
            if col in df.columns:
                if not np.issubdtype(df[col].dtype, np.number):
                    is_valid = False
                    msg = f"Column {col} should be numeric but is {df[col].dtype}"
                    messages.append(msg)
                    logger.error(msg)
        
        # Validate categorical columns
        cat_cols = self.config['features']['categorical_features']
        for col in cat_cols:
            if col in df.columns:
                unique_values = df[col].nunique()
                if unique_values < 2:
                    msg = f"Warning: Column {col} has only {unique_values} unique values"
                    messages.append(msg)
                    logger.warning(msg)
                elif unique_values > 100:
                    msg = f"Warning: Column {col} has high cardinality ({unique_values} values)"
                    messages.append(msg)
                    logger.warning(msg)
        
        # Check for obvious data quality issues
        self._check_data_quality(df, messages)
        
        return is_valid, messages
    
    def _check_data_quality(self, df: pd.DataFrame, messages: List[str]) -> None:
        """Perform additional data quality checks.
        
        Args:
            df: Input dataframe
            messages: List to append messages to
        """
        # Check for age range
        if 'age' in df.columns:
            if df['age'].min() < 0 or df['age'].max() > 120:
                msg = f"Warning: Age values outside reasonable range: [{df['age'].min()}, {df['age'].max()}]"
                messages.append(msg)
                logger.warning(msg)
        
        # Check for tenure range
        if 'tenure_months' in df.columns:
            if df['tenure_months'].min() < 0:
                msg = f"Warning: Negative tenure values found: {df['tenure_months'].min()}"
                messages.append(msg)
                logger.warning(msg)
        
        # Check for duplicate records
        duplicates = df.duplicated().sum()
        if duplicates > 0:
            msg = f"Warning: Found {duplicates} duplicate records"
            messages.append(msg)
            logger.warning(msg)

    def generate_data_quality_report(self, df: pd.DataFrame) -> Dict:
        """Generate a comprehensive data quality report.
        
        Args:
            df: Input dataframe
            
        Returns:
            Dictionary containing data quality metrics
        """
        report = {
            'record_count': len(df),
            'duplicate_count': df.duplicated().sum(),
            'missing_values': df[self.required_columns].isnull().sum().to_dict(),
            'column_types': df[self.required_columns].dtypes.to_dict(),
            'numeric_stats': {},
            'categorical_stats': {}
        }
        
        # Numeric column statistics
        for col in self.config['features']['numeric_features']:
            if col in df.columns:
                report['numeric_stats'][col] = {
                    'min': df[col].min(),
                    'max': df[col].max(),
                    'mean': df[col].mean(),
                    'median': df[col].median(),
                    'std': df[col].std()
                }
        
        # Categorical column statistics
        for col in self.config['features']['categorical_features']:
            if col in df.columns:
                report['categorical_stats'][col] = {
                    'unique_values': df[col].nunique(),
                    'value_counts': df[col].value_counts().to_dict()
                }
        
        return report