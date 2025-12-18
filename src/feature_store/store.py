"""
Wind Turbine Feature Store Module
Manages SageMaker Feature Store operations
"""

import sagemaker
import boto3
import pandas as pd
import time
import yaml
from sagemaker.session import Session
from sagemaker import get_execution_role
from sagemaker.feature_store.feature_group import FeatureGroup
from sagemaker.feature_store.feature_definition import FeatureDefinition, FeatureTypeEnum


class FeatureStoreManager:
    """Manage SageMaker Feature Store operations"""
    
    def __init__(self, config_path="config/config.yaml"):
        """Initialize Feature Store manager"""
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        # Setup SageMaker session
        self.prefix = self.config['feature_store']['prefix']
        self.role = get_execution_role()
        self.sagemaker_session = Session()
        self.region = self.sagemaker_session.boto_region_name
        self.s3_bucket_name = self.sagemaker_session.default_bucket()
        
        # Generate unique feature group name
        self.feature_group_name = self._generate_feature_group_name()
        self.feature_group = None
        
        print(f"Region: {self.region}")
        print(f"S3 Bucket: {self.s3_bucket_name}")
        print(f"Feature Group Name: {self.feature_group_name}")
    
    def _generate_feature_group_name(self):
        """Generate unique feature group name with timestamp"""
        from datetime import datetime
        timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        prefix = self.config['feature_store']['feature_group_prefix']
        return f"{prefix}-{timestamp}"
    
    def load_data(self, file_path):
        """Load transformed features from CSV"""
        df = pd.read_csv(file_path)
        print(f"Loaded {len(df)} records with {len(df.columns)} features")
        return df
    
    def prepare_data_types(self, df):
        """Ensure correct data types for Feature Store"""
        # turbine_id_encoded must be integer
        if 'turbine_id_encoded' in df.columns:
            df['turbine_id_encoded'] = df['turbine_id_encoded'].astype(int)
        
        # Integer columns
        int_cols = ['hour', 'day_of_week', 'month', 'day', 'is_weekend',
                   'hub_speed_1', 'hub_speed_2', 'hub_speed_3', 'hub_speed_4', 'hub_speed_5',
                   'failure_status']
        
        for col in int_cols:
            if col in df.columns:
                df[col] = df[col].astype(int)
        
        # Float columns
        float_cols = ['power', 'wind_speed', 'geartemp', 'generatortemp',
                     'downtime_minutes', 'temp_difference', 'power_efficiency', 'avg_temp']
        
        for col in float_cols:
            if col in df.columns:
                df[col] = df[col].astype(float)
        
        print("Data types prepared for Feature Store")
        return df
    
    def create_feature_group(self, df):
        """
        Create Feature Group in SageMaker Feature Store
        
        Parameters:
        -----------
        df : pd.DataFrame
            DataFrame with features
            
        Returns:
        --------
        FeatureGroup
            Created feature group
        """
        # Create feature group object
        self.feature_group = FeatureGroup(
            name=self.feature_group_name,
            sagemaker_session=self.sagemaker_session
        )
        
        # Load feature definitions from DataFrame
        self.feature_group.load_feature_definitions(data_frame=df)
        
        print(f"\nFeature Definitions:")
        for fd in self.feature_group.feature_definitions:
            print(f"  - {fd.feature_name}: {fd.feature_type}")
        
        return self.feature_group
    
    def create_in_aws(self):
        """Create the Feature Group in AWS"""
        print("\nCreating Feature Group in AWS...")
        
        self.feature_group.create(
            s3_uri=f"s3://{self.s3_bucket_name}/{self.prefix}",
            record_identifier_name="turbine_id_encoded",
            event_time_feature_name="event_time",
            role_arn=self.role,
            enable_online_store=True
        )
        
        # Wait for creation
        self._wait_for_feature_group_creation()
        
        print(f"✅ Feature Group '{self.feature_group_name}' created successfully!")
        return self.feature_group
    
    def _wait_for_feature_group_creation(self):
        """Wait for feature group to be created"""
        status = self.feature_group.describe().get("FeatureGroupStatus")
        
        while status == "Creating":
            print(f"Status: {status}...")
            time.sleep(5)
            status = self.feature_group.describe().get("FeatureGroupStatus")
        
        if status != "Created":
            raise RuntimeError(f"Feature Group creation failed with status: {status}")
        
        print(f"Final Status: {status}")
    
    def add_feature_metadata(self):
        """Add descriptions to features"""
        metadata = {
            "turbine_id_encoded": "Encoded turbine identifier",
            "event_time": "Event timestamp for Feature Store",
            "power": "Normalized power output",
            "wind_speed": "Normalized wind speed",
            "geartemp": "Normalized gearbox temperature",
            "generatortemp": "Normalized generator temperature",
            "downtime_minutes": "Normalized downtime duration",
            "hour": "Hour of day (0-23)",
            "day_of_week": "Day of week (0-6)",
            "month": "Month (1-12)",
            "day": "Day of month",
            "is_weekend": "Weekend indicator (0/1)",
            "temp_difference": "Temperature difference (gear - generator)",
            "power_efficiency": "Power per unit wind speed",
            "avg_temp": "Average temperature",
            "failure_status": "Target: 0=No Failure, 1=Failure"
        }
        
        for feature_name, description in metadata.items():
            try:
                self.feature_group.update_feature_metadata(
                    feature_name=feature_name,
                    description=description
                )
            except Exception as e:
                print(f"Warning: Could not add metadata for {feature_name}: {e}")
        
        print("Feature metadata added")
    
    def ingest_data(self, df, max_workers=3):
        """
        Ingest data into Feature Store
        
        Parameters:
        -----------
        df : pd.DataFrame
            Data to ingest
        max_workers : int
            Number of parallel workers
        """
        print(f"\nIngesting {len(df)} records...")
        
        self.feature_group.ingest(
            data_frame=df,
            max_workers=max_workers,
            wait=True
        )
        
        print(f"✅ Ingested {len(df)} records successfully!")
    
    def get_record(self, turbine_id):
        """
        Retrieve a record from online store
        
        Parameters:
        -----------
        turbine_id : str or int
            Turbine ID to retrieve
            
        Returns:
        --------
        dict
            Feature record
        """
        featurestore_runtime = self.sagemaker_session.boto_session.client(
            "sagemaker-featurestore-runtime",
            region_name=self.region
        )
        
        record = featurestore_runtime.get_record(
            FeatureGroupName=self.feature_group_name,
            RecordIdentifierValueAsString=str(turbine_id)
        )
        
        return record
    
    def add_new_feature(self, feature_name, feature_type="String"):
        """
        Add a new feature to the Feature Group
        
        Parameters:
        -----------
        feature_name : str
            Name of new feature
        feature_type : str
            Type: 'String', 'Integral', or 'Fractional'
        """
        type_mapping = {
            "String": FeatureTypeEnum.STRING,
            "Integral": FeatureTypeEnum.INTEGRAL,
            "Fractional": FeatureTypeEnum.FRACTIONAL
        }
        
        self.feature_group.update(
            feature_additions=[
                FeatureDefinition(
                    feature_name=feature_name,
                    feature_type=type_mapping.get(feature_type, FeatureTypeEnum.STRING)
                )
            ]
        )
        
        print(f"Added new feature: {feature_name} ({feature_type})")
    
    def describe(self):
        """Get Feature Group description"""
        return self.feature_group.describe()
    
    def run_feature_store(self, input_path):
        """
        Run complete Feature Store pipeline
        
        Parameters:
        -----------
        input_path : str
            Path to transformed features CSV
            
        Returns:
        --------
        str
            Feature Group name
        """
        print("\n" + "="*50)
        print("Starting Feature Store Pipeline")
        print("="*50)
        
        # Load data
        df = self.load_data(input_path)
        
        # Prepare data types
        df = self.prepare_data_types(df)
        
        # Create feature group
        self.create_feature_group(df)
        
        # Create in AWS
        self.create_in_aws()
        
        # Add metadata
        self.add_feature_metadata()
        
        # Ingest data
        self.ingest_data(df)
        
        print("\n" + "="*50)
        print("Feature Store Pipeline Complete!")
        print(f"Feature Group: {self.feature_group_name}")
        print("="*50)
        
        return self.feature_group_name


# For direct execution
if __name__ == "__main__":
    manager = FeatureStoreManager()
    fg_name = manager.run_feature_store("data/processed/windturbine_features.csv")
    print(f"Created: {fg_name}")
