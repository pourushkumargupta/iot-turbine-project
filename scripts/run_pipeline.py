"""
Wind Turbine MLOps Pipeline Runner
Runs the complete ML pipeline from data extraction to model training
"""

import sys
import os
import argparse

# Add src to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data.extract import RedshiftExtractor
from src.features.engineering import FeatureEngineer
from src.feature_store.store import FeatureStoreManager
from src.models.train import ModelTrainer


def run_extraction(config_path="config/config.yaml"):
    """Step 1: Extract data from Redshift"""
    print("\n" + "="*60)
    print("STEP 1: DATA EXTRACTION")
    print("="*60)
    
    extractor = RedshiftExtractor(config_path)
    df = extractor.run_extraction("data/raw")
    
    return df


def run_feature_engineering(config_path="config/config.yaml"):
    """Step 2: Feature Engineering"""
    print("\n" + "="*60)
    print("STEP 2: FEATURE ENGINEERING")
    print("="*60)
    
    engineer = FeatureEngineer(config_path)
    df = engineer.run_engineering(
        input_path="data/raw/final_merge_dataset.csv",
        output_path="data/processed"
    )
    
    return df


def run_feature_store(config_path="config/config.yaml"):
    """Step 3: Feature Store Ingestion"""
    print("\n" + "="*60)
    print("STEP 3: FEATURE STORE")
    print("="*60)
    
    manager = FeatureStoreManager(config_path)
    fg_name = manager.run_feature_store("data/processed/windturbine_features.csv")
    
    return fg_name


def run_model_training(config_path="config/config.yaml"):
    """Step 4: Model Training"""
    print("\n" + "="*60)
    print("STEP 4: MODEL TRAINING")
    print("="*60)
    
    trainer = ModelTrainer(config_path)
    results = trainer.run_training(
        input_path="data/processed/windturbine_features.csv",
        output_path="outputs/models"
    )
    
    return results


def run_full_pipeline(config_path="config/config.yaml", skip_feature_store=False):
    """
    Run the complete MLOps pipeline
    
    Parameters:
    -----------
    config_path : str
        Path to configuration file
    skip_feature_store : bool
        Skip Feature Store step (useful for quick testing)
    """
    print("\n" + "#"*60)
    print("#" + " "*15 + "WIND TURBINE MLOPS PIPELINE" + " "*15 + "#")
    print("#"*60)
    
    # Step 1: Data Extraction
    try:
        run_extraction(config_path)
    except Exception as e:
        print(f"⚠️ Data extraction failed: {e}")
        print("Using existing data files if available...")
    
    # Step 2: Feature Engineering
    run_feature_engineering(config_path)
    
    # Step 3: Feature Store (optional)
    if not skip_feature_store:
        try:
            run_feature_store(config_path)
        except Exception as e:
            print(f"⚠️ Feature Store step failed: {e}")
            print("Continuing with model training...")
    else:
        print("\n⏭️ Skipping Feature Store step")
    
    # Step 4: Model Training
    results = run_model_training(config_path)
    
    # Summary
    print("\n" + "#"*60)
    print("#" + " "*20 + "PIPELINE COMPLETE" + " "*20 + "#")
    print("#"*60)
    
    print("\n📊 Model Comparison Results:")
    print(results.to_string(index=False))
    
    print("\n📁 Output Files:")
    print("  - data/raw/windturbine_data.csv")
    print("  - data/raw/windturbine_maintenance.csv")
    print("  - data/raw/final_merge_dataset.csv")
    print("  - data/processed/windturbine_features.csv")
    print("  - outputs/models/model_comparison_results.csv")
    print("  - outputs/models/model_comparison.png")
    print("  - outputs/models/feature_importance.png")
    print("  - outputs/models/best_model_*.joblib")
    
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Wind Turbine MLOps Pipeline")
    
    parser.add_argument(
        "--config", 
        type=str, 
        default="config/config.yaml",
        help="Path to configuration file"
    )
    
    parser.add_argument(
        "--step",
        type=str,
        choices=["extract", "features", "store", "train", "all"],
        default="all",
        help="Which step to run (default: all)"
    )
    
    parser.add_argument(
        "--skip-feature-store",
        action="store_true",
        help="Skip Feature Store step"
    )
    
    args = parser.parse_args()
    
    if args.step == "extract":
        run_extraction(args.config)
    elif args.step == "features":
        run_feature_engineering(args.config)
    elif args.step == "store":
        run_feature_store(args.config)
    elif args.step == "train":
        run_model_training(args.config)
    else:
        run_full_pipeline(args.config, args.skip_feature_store)
