"""
Wind Turbine Data Extraction Module
Extracts data from Amazon Redshift Serverless
"""

import boto3
import pandas as pd
import time
import yaml
import os


class RedshiftExtractor:
    """Extract wind turbine data from Amazon Redshift Serverless"""
    
    def __init__(self, config_path="config/config.yaml"):
        """Initialize with configuration"""
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        self.region = self.config['aws']['region']
        self.workgroup = self.config['aws']['workgroup']
        self.database = self.config['aws']['database']
        self.client = boto3.client("redshift-data", region_name=self.region)
    
    def fetch_redshift(self, sql):
        """
        Execute SQL query on Redshift and return DataFrame
        
        Parameters:
        -----------
        sql : str
            SQL query to execute
            
        Returns:
        --------
        pd.DataFrame
            Query results as DataFrame
        """
        # Execute query
        response = self.client.execute_statement(
            WorkgroupName=self.workgroup,
            Database=self.database,
            Sql=sql
        )
        query_id = response["Id"]
        print(f"Query started: {query_id}")

        # Wait for query to complete
        while True:
            status = self.client.describe_statement(Id=query_id)
            state = status["Status"]
            if state in ("FINISHED", "FAILED", "ABORTED"):
                break
            time.sleep(1)

        print(f"Status: {state}")
        if state != "FINISHED":
            print(f"Error: {status.get('Error')}")
            return pd.DataFrame()

        # Get results
        result = self.client.get_statement_result(Id=query_id)
        cols = [col["name"] for col in result["ColumnMetadata"]]
        rows = []
        for record in result["Records"]:
            row = []
            for c in record:
                row.append(
                    c.get("stringValue")
                    or c.get("doubleValue")
                    or c.get("longValue")
                    or None
                )
            rows.append(row)

        return pd.DataFrame(rows, columns=cols)
    
    def extract_sensor_data(self, output_path=None):
        """
        Extract sensor data from Redshift
        
        Parameters:
        -----------
        output_path : str, optional
            Path to save CSV file
            
        Returns:
        --------
        pd.DataFrame
            Sensor data
        """
        table = self.config['tables']['sensor']
        sql = f"SELECT * FROM {table};"
        
        print("Extracting sensor data...")
        df = self.fetch_redshift(sql)
        
        if output_path:
            df.to_csv(output_path, index=False)
            print(f"Saved sensor data to: {output_path}")
        
        return df
    
    def extract_maintenance_data(self, output_path=None):
        """
        Extract maintenance data from Redshift
        
        Parameters:
        -----------
        output_path : str, optional
            Path to save CSV file
            
        Returns:
        --------
        pd.DataFrame
            Maintenance data
        """
        table = self.config['tables']['maintenance']
        sql = f"SELECT * FROM {table};"
        
        print("Extracting maintenance data...")
        df = self.fetch_redshift(sql)
        
        if output_path:
            df.to_csv(output_path, index=False)
            print(f"Saved maintenance data to: {output_path}")
        
        return df
    
    def merge_datasets(self, sensor_df, maint_df, output_path=None):
        """
        Merge sensor and maintenance data
        
        Parameters:
        -----------
        sensor_df : pd.DataFrame
            Sensor data
        maint_df : pd.DataFrame
            Maintenance data
        output_path : str, optional
            Path to save merged CSV
            
        Returns:
        --------
        pd.DataFrame
            Merged dataset
        """
        # Select important columns from sensor data
        sensor_cols = [
            c for c in sensor_df.columns
            if c.lower() in [
                "turbine_id", "timestamp", "wind_speed",
                "power", "hub_speed", "geartemp", "generatortemp"
            ]
        ]
        
        # Select important columns from maintenance data
        maint_cols = [
            c for c in maint_df.columns
            if c.lower() in ["downtime_minutes", "failure_status"]
        ]
        
        sensor_sub = sensor_df[sensor_cols].copy()
        maint_sub = maint_df[maint_cols].copy()
        
        # Trim to smaller row count
        n = min(len(sensor_sub), len(maint_sub))
        sensor_trim = sensor_sub.iloc[:n].reset_index(drop=True)
        maint_trim = maint_sub.iloc[:n].reset_index(drop=True)
        
        # Combine side-by-side
        final = pd.concat([sensor_trim, maint_trim], axis=1)
        
        if output_path:
            final.to_csv(output_path, index=False)
            print(f"Saved merged data to: {output_path}")
        
        print(f"Merged dataset shape: {final.shape}")
        print(f"Columns: {final.columns.tolist()}")
        
        return final
    
    def run_extraction(self, raw_data_path="data/raw"):
        """
        Run complete extraction pipeline
        
        Parameters:
        -----------
        raw_data_path : str
            Directory to save raw data files
            
        Returns:
        --------
        pd.DataFrame
            Final merged dataset
        """
        os.makedirs(raw_data_path, exist_ok=True)
        
        # Extract sensor data
        sensor_file = os.path.join(raw_data_path, "windturbine_data.csv")
        sensor_df = self.extract_sensor_data(sensor_file)
        
        # Extract maintenance data
        maint_file = os.path.join(raw_data_path, "windturbine_maintenance.csv")
        maint_df = self.extract_maintenance_data(maint_file)
        
        # Merge datasets
        merged_file = os.path.join(raw_data_path, "final_merge_dataset.csv")
        merged_df = self.merge_datasets(sensor_df, maint_df, merged_file)
        
        print("\n✅ Data extraction complete!")
        return merged_df


# For direct execution
if __name__ == "__main__":
    extractor = RedshiftExtractor()
    df = extractor.run_extraction()
    print(df.head())
