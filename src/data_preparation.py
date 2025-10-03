import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

class DataPreparation:
    def __init__(self):
        self.numeric_features = ['age']
        self.categorical_features = ['plan_type', 'region']
        self.target = 'churn'  # We'll need to create this
        self.preprocessor = None

    def load_data(self, file_path):
        """Load the dataset from CSV file."""
        return pd.read_csv(file_path)

    def create_age_groups(self, df):
        """Create age groups from continuous age variable."""
        bins = [0, 25, 35, 50, 100]
        labels = ['young', 'adult', 'middle', 'senior']
        df['age_group'] = pd.cut(df['age'], bins=bins, labels=labels)
        self.categorical_features.append('age_group')
        return df

    def create_signup_features(self, df):
        """Create features from signup date."""
        df['signup_date'] = pd.to_datetime(df['signup_date'])
        df['tenure_months'] = ((pd.Timestamp.now() - df['signup_date']).dt.days / 30).astype(int)
        
        # Create tenure-based features
        df['is_new_customer'] = (df['tenure_months'] <= 3).astype(int)
        df['is_loyal_customer'] = (df['tenure_months'] > 24).astype(int)
        
        self.numeric_features.extend(['tenure_months', 'is_new_customer', 'is_loyal_customer'])
        return df

    def create_synthetic_features(self, df):
        """Create synthetic features that typically influence churn."""
        # Simulate monthly charges based on plan type
        plan_costs = {'Basic': 30, 'Standard': 50, 'Premium': 80}
        df['monthly_charges'] = df['plan_type'].map(plan_costs)
        
        # Add random variation to charges
        np.random.seed(42)
        df['monthly_charges'] += np.random.normal(0, 5, len(df))
        
        # Create usage patterns
        df['usage_score'] = np.random.uniform(0, 100, len(df))
        
        # Create support interaction features
        df['support_calls'] = np.random.poisson(2, len(df))
        df['payment_delays'] = np.random.poisson(0.5, len(df))
        
        self.numeric_features.extend(['monthly_charges', 'usage_score', 'support_calls', 'payment_delays'])
        return df

    def create_churn_target(self, df):
        """Create realistic synthetic churn based on multiple factors."""
        # Calculate churn probability based on various factors
        churn_prob = (
            0.1 +  # base churn rate
            0.2 * (df['age'] > 60).astype(float) +  # older customers
            0.3 * (df['tenure_months'] <= 3).astype(float) +  # new customers
            0.2 * (df['support_calls'] > 3).astype(float) +  # high support needs
            0.25 * (df['payment_delays'] > 1).astype(float) +  # payment issues
            0.15 * (df['usage_score'] < 20).astype(float) -  # low engagement
            0.2 * (df['tenure_months'] > 24).astype(float)  # loyalty bonus
        )
        
        # Normalize probabilities to [0, 1]
        churn_prob = (churn_prob - churn_prob.min()) / (churn_prob.max() - churn_prob.min())
        
        # Generate binary churn labels with some randomness
        np.random.seed(42)
        df['churn'] = (churn_prob > np.random.uniform(0.3, 0.7, len(df))).astype(int)
        return df

    def build_preprocessor(self):
        """Build the preprocessing pipeline."""
        numeric_transformer = Pipeline(steps=[
            ('imputer', SimpleImputer(strategy='median')),
            ('scaler', StandardScaler())
        ])

        categorical_transformer = Pipeline(steps=[
            ('imputer', SimpleImputer(strategy='most_frequent')),
            ('onehot', OneHotEncoder(drop='first', sparse_output=False))
        ])

        self.preprocessor = ColumnTransformer(
            transformers=[
                ('num', numeric_transformer, self.numeric_features),
                ('cat', categorical_transformer, self.categorical_features)
            ])

        return self.preprocessor

    def prepare_data(self, df):
        """Apply all preprocessing steps."""
        # Drop unnecessary columns
        df = df.drop(['customer_id', 'name'], axis=1)

        # Create features
        df = self.create_age_groups(df)
        df = self.create_signup_features(df)
        df = self.create_synthetic_features(df)
        df = self.create_churn_target(df)

        # Print data summary
        self._print_data_summary(df)

        # Separate features and target
        X = df.drop(self.target, axis=1)
        y = df[self.target]

        return X, y

    def _print_data_summary(self, df):
        """Print a business-friendly summary of the data."""
        print("\n=== Customer Base Overview ===")
        print(f"Total Customers: {len(df):,}")
        print(f"Churn Rate: {df['churn'].mean()*100:.1f}%")
        
        print("\n=== Customer Segments ===")
        print(f"New Customers (≤3 months): {df['is_new_customer'].sum():,}")
        print(f"Loyal Customers (>2 years): {df['is_loyal_customer'].sum():,}")
        
        print("\n=== Plan Distribution ===")
        plan_dist = df['plan_type'].value_counts()
        for plan, count in plan_dist.items():
            print(f"{plan}: {count:,} ({count/len(df)*100:.1f}%)")