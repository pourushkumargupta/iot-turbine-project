"""
Wind Turbine Feature Engineering Module
Transforms raw data into ML-ready features
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, MinMaxScaler
from datetime import datetime, timezone
import yaml
import os


class FeatureEngineer:
    """Feature engineering for wind turbine data"""
    
    def __init__(self, config_path="config/config.yaml"):
        """Initialize with configuration"""
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        self.scaler = MinMaxScaler()
        self.label_encoder = LabelEncoder()
    
    def load_data(self, file_path):
        """Load dataset from CSV"""
        df = pd.read_csv(file_path)
        print(f"Loaded dataset: {df.shape}")
        return df
    
    def handle_missing_values(self, df):
        """Handle missing values in the dataset"""
        # Fill downtime_minutes NaN with 0 (no downtime)
        if 'downtime_minutes' in df.columns:
            df['downtime_minutes'] = df['downtime_minutes'].fillna(0)
        
        print(f"Missing values after handling: {df.isnull().sum().sum()}")
        return df
    
    def extract_datetime_features(self, df):
        """Extract features from timestamp column"""
        if 'timestamp' not in df.columns:
            print("No timestamp column found")
            return df
        
        # Convert to datetime
        df['timestamp'] = pd.to_datetime(df['timestamp'])
        
        # Extract time features
        df['hour'] = df['timestamp'].dt.hour
        df['day_of_week'] = df['timestamp'].dt.dayofweek
        df['month'] = df['timestamp'].dt.month
        df['day'] = df['timestamp'].dt.day
        df['is_weekend'] = (df['day_of_week'] >= 5).astype(int)
        
        print("Extracted datetime features: hour, day_of_week, month, day, is_weekend")
        return df
    
    def add_event_time(self, df):
        """Add event_time column for Feature Store compatibility"""
        current_time = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"
        df['event_time'] = current_time
        print(f"Added event_time: {current_time}")
        return df
    
    def encode_target(self, df):
        """Encode failure_status target column"""
        if 'failure_status' not in df.columns:
            print("No failure_status column found")
            return df
        
        # Map to binary: No Failure -> 0, Failure -> 1
        df['failure_status'] = df['failure_status'].map({
            'No Failure': 0, 
            'Failure': 1
        })
        
        print("Encoded failure_status: No Failure=0, Failure=1")
        return df
    
    def encode_turbine_id(self, df):
        """Label encode turbine_id"""
        if 'turbine_id' not in df.columns:
            print("No turbine_id column found")
            return df
        
        df['turbine_id_encoded'] = self.label_encoder.fit_transform(df['turbine_id'])
        print(f"Encoded turbine_id: {df['turbine_id_encoded'].nunique()} unique turbines")
        return df
    
    def create_derived_features(self, df):
        """Create derived features from existing columns"""
        # Temperature difference
        if 'geartemp' in df.columns and 'generatortemp' in df.columns:
            df['temp_difference'] = df['geartemp'] - df['generatortemp']
        
        # Power efficiency (power per unit wind speed)
        if 'power' in df.columns and 'wind_speed' in df.columns:
            df['power_efficiency'] = df['power'] / (df['wind_speed'] + 1)  # +1 to avoid division by zero
        
        # Average temperature
        if 'geartemp' in df.columns and 'generatortemp' in df.columns:
            df['avg_temp'] = (df['geartemp'] + df['generatortemp']) / 2
        
        print("Created derived features: temp_difference, power_efficiency, avg_temp")
        return df
    
    def one_hot_encode_hub_speed(self, df):
        """One-hot encode hub_speed column"""
        if 'hub_speed' not in df.columns:
            print("No hub_speed column found")
            return df
        
        # Create one-hot encoded columns
        for speed in range(1, 6):
            df[f'hub_speed_{speed}'] = (df['hub_speed'] == speed).astype(int)
        
        print("One-hot encoded hub_speed: hub_speed_1 to hub_speed_5")
        return df
    
    def normalize_features(self, df):
        """Normalize numeric features using MinMaxScaler"""
        # Columns to normalize
        numeric_cols = ['power', 'wind_speed', 'geartemp', 'generatortemp', 
                       'downtime_minutes', 'temp_difference', 'power_efficiency', 'avg_temp']
        
        # Filter to existing columns
        cols_to_normalize = [col for col in numeric_cols if col in df.columns]
        
        if cols_to_normalize:
            df[cols_to_normalize] = self.scaler.fit_transform(df[cols_to_normalize])
            print(f"Normalized columns: {cols_to_normalize}")
        
        return df
    
    def cleanup_columns(self, df):
        """Drop original columns that are no longer needed"""
        cols_to_drop = ['timestamp', 'turbine_id', 'hub_speed']
        cols_to_drop = [col for col in cols_to_drop if col in df.columns]
        
        df = df.drop(columns=cols_to_drop)
        print(f"Dropped columns: {cols_to_drop}")
        return df
    
    def reorder_columns(self, df):
        """Reorder columns for Feature Store"""
        # Desired column order
        first_cols = ['turbine_id_encoded', 'event_time']
        
        # Get remaining columns
        other_cols = [col for col in df.columns if col not in first_cols]
        
        # Ensure failure_status is last
        if 'failure_status' in other_cols:
            other_cols.remove('failure_status')
            other_cols.append('failure_status')
        
        # Reorder
        new_order = first_cols + other_cols
        df = df[[col for col in new_order if col in df.columns]]
        
        return df
    
    def transform(self, df):
        """
        Apply all feature engineering transformations
        
        Parameters:
        -----------
        df : pd.DataFrame
            Raw dataset
            
        Returns:
        --------
        pd.DataFrame
            Transformed dataset
        """
        print("\n" + "="*50)
        print("Starting Feature Engineering")
        print("="*50)
        
        # Apply transformations in order
        df = self.handle_missing_values(df)
        df = self.extract_datetime_features(df)
        df = self.add_event_time(df)
        df = self.encode_target(df)
        df = self.encode_turbine_id(df)
        df = self.create_derived_features(df)
        df = self.one_hot_encode_hub_speed(df)
        df = self.normalize_features(df)
        df = self.cleanup_columns(df)
        df = self.reorder_columns(df)
        
        print("\n" + "="*50)
        print(f"Feature Engineering Complete!")
        print(f"Final shape: {df.shape}")
        print(f"Columns: {df.columns.tolist()}")
        print("="*50)
        
        return df
    
    def run_engineering(self, input_path, output_path="data/processed"):
        """
        Run complete feature engineering pipeline
        
        Parameters:
        -----------
        input_path : str
            Path to input CSV file
        output_path : str
            Directory to save processed data
            
        Returns:
        --------
        pd.DataFrame
            Transformed dataset
        """
        os.makedirs(output_path, exist_ok=True)
        
        # Load data
        df = self.load_data(input_path)
        
        # Transform
        df_transformed = self.transform(df)
        
        # Save
        output_file = os.path.join(output_path, "windturbine_features.csv")
        df_transformed.to_csv(output_file, index=False)
        print(f"\n✅ Saved transformed data to: {output_file}")
        
        return df_transformed


# For direct execution
if __name__ == "__main__":
    engineer = FeatureEngineer()
    df = engineer.run_engineering("data/raw/final_merge_dataset.csv")
    print(df.head())
