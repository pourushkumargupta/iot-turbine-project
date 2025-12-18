"""
Wind Turbine Model Training Module
Trains and compares multiple ML models for failure prediction
"""

import pandas as pd
import numpy as np
import yaml
import os
import joblib
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, 
    f1_score, roc_auc_score, confusion_matrix, classification_report
)
import xgboost as xgb
import matplotlib.pyplot as plt
import seaborn as sns


class ModelTrainer:
    """Train and compare ML models for wind turbine failure prediction"""
    
    def __init__(self, config_path="config/config.yaml"):
        """Initialize model trainer"""
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        self.models = {}
        self.results = []
        self.best_model = None
        self.best_model_name = None
    
    def load_data(self, file_path):
        """Load features from CSV"""
        df = pd.read_csv(file_path)
        print(f"Loaded dataset: {df.shape}")
        return df
    
    def prepare_data(self, df):
        """
        Prepare data for training
        
        Parameters:
        -----------
        df : pd.DataFrame
            Feature dataset
            
        Returns:
        --------
        tuple
            X_train, X_test, y_train, y_test
        """
        # Drop non-feature columns
        cols_to_drop = ['turbine_id_encoded', 'event_time']
        X = df.drop(columns=cols_to_drop + ['failure_status'], errors='ignore')
        y = df['failure_status']
        
        # Train-test split
        test_size = self.config['model']['test_size']
        random_state = self.config['model']['random_state']
        
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, 
            test_size=test_size, 
            random_state=random_state,
            stratify=y
        )
        
        print(f"Training set: {X_train.shape}")
        print(f"Test set: {X_test.shape}")
        print(f"Target distribution - Train: {y_train.value_counts().to_dict()}")
        print(f"Target distribution - Test: {y_test.value_counts().to_dict()}")
        
        return X_train, X_test, y_train, y_test
    
    def train_xgboost(self, X_train, y_train):
        """Train XGBoost model"""
        print("\nTraining XGBoost...")
        
        params = self.config['model']['xgboost']
        model = xgb.XGBClassifier(
            max_depth=params['max_depth'],
            learning_rate=params['eta'],
            objective=params['objective'],
            n_estimators=params['num_round'],
            use_label_encoder=False,
            eval_metric='logloss',
            random_state=self.config['model']['random_state']
        )
        
        model.fit(X_train, y_train)
        self.models['XGBoost'] = model
        
        return model
    
    def train_random_forest(self, X_train, y_train):
        """Train Random Forest model"""
        print("\nTraining Random Forest...")
        
        params = self.config['model']['random_forest']
        model = RandomForestClassifier(
            n_estimators=params['n_estimators'],
            max_depth=params['max_depth'],
            random_state=self.config['model']['random_state']
        )
        
        model.fit(X_train, y_train)
        self.models['Random Forest'] = model
        
        return model
    
    def train_logistic_regression(self, X_train, y_train):
        """Train Logistic Regression model"""
        print("\nTraining Logistic Regression...")
        
        params = self.config['model']['logistic_regression']
        model = LogisticRegression(
            max_iter=params['max_iter'],
            random_state=self.config['model']['random_state']
        )
        
        model.fit(X_train, y_train)
        self.models['Logistic Regression'] = model
        
        return model
    
    def train_gradient_boosting(self, X_train, y_train):
        """Train Gradient Boosting model"""
        print("\nTraining Gradient Boosting...")
        
        model = GradientBoostingClassifier(
            n_estimators=100,
            max_depth=5,
            random_state=self.config['model']['random_state']
        )
        
        model.fit(X_train, y_train)
        self.models['Gradient Boosting'] = model
        
        return model
    
    def train_svm(self, X_train, y_train):
        """Train SVM model"""
        print("\nTraining SVM...")
        
        model = SVC(
            kernel='rbf',
            probability=True,
            random_state=self.config['model']['random_state']
        )
        
        model.fit(X_train, y_train)
        self.models['SVM'] = model
        
        return model
    
    def evaluate_model(self, model, model_name, X_test, y_test):
        """
        Evaluate model performance
        
        Parameters:
        -----------
        model : sklearn model
            Trained model
        model_name : str
            Name of the model
        X_test : pd.DataFrame
            Test features
        y_test : pd.Series
            Test labels
            
        Returns:
        --------
        dict
            Performance metrics
        """
        # Predictions
        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)[:, 1] if hasattr(model, 'predict_proba') else y_pred
        
        # Calculate metrics
        metrics = {
            'Model': model_name,
            'Accuracy': accuracy_score(y_test, y_pred),
            'Precision': precision_score(y_test, y_pred, zero_division=0),
            'Recall': recall_score(y_test, y_pred, zero_division=0),
            'F1 Score': f1_score(y_test, y_pred, zero_division=0),
            'ROC AUC': roc_auc_score(y_test, y_prob)
        }
        
        return metrics
    
    def train_all_models(self, X_train, X_test, y_train, y_test):
        """
        Train and evaluate all models
        
        Returns:
        --------
        pd.DataFrame
            Comparison of all models
        """
        print("\n" + "="*50)
        print("Training All Models")
        print("="*50)
        
        # Train each model
        self.train_xgboost(X_train, y_train)
        self.train_random_forest(X_train, y_train)
        self.train_logistic_regression(X_train, y_train)
        self.train_gradient_boosting(X_train, y_train)
        self.train_svm(X_train, y_train)
        
        # Evaluate each model
        print("\n" + "="*50)
        print("Evaluating Models")
        print("="*50)
        
        self.results = []
        for name, model in self.models.items():
            metrics = self.evaluate_model(model, name, X_test, y_test)
            self.results.append(metrics)
            print(f"\n{name}:")
            print(f"  Accuracy: {metrics['Accuracy']:.4f}")
            print(f"  F1 Score: {metrics['F1 Score']:.4f}")
            print(f"  ROC AUC:  {metrics['ROC AUC']:.4f}")
        
        # Create results DataFrame
        results_df = pd.DataFrame(self.results)
        results_df = results_df.sort_values('F1 Score', ascending=False)
        
        # Identify best model
        self.best_model_name = results_df.iloc[0]['Model']
        self.best_model = self.models[self.best_model_name]
        
        print(f"\n🏆 Best Model: {self.best_model_name}")
        
        return results_df
    
    def plot_comparison(self, results_df, output_path="outputs/models"):
        """Plot model comparison chart"""
        os.makedirs(output_path, exist_ok=True)
        
        fig, ax = plt.subplots(figsize=(10, 6))
        
        metrics_to_plot = ['Accuracy', 'Precision', 'Recall', 'F1 Score', 'ROC AUC']
        x = np.arange(len(results_df))
        width = 0.15
        
        for i, metric in enumerate(metrics_to_plot):
            ax.bar(x + i * width, results_df[metric], width, label=metric)
        
        ax.set_xlabel('Models')
        ax.set_ylabel('Score')
        ax.set_title('Model Comparison')
        ax.set_xticks(x + width * 2)
        ax.set_xticklabels(results_df['Model'], rotation=45, ha='right')
        ax.legend(loc='lower right')
        ax.set_ylim(0, 1.1)
        
        plt.tight_layout()
        
        # Save plot
        plot_path = os.path.join(output_path, "model_comparison.png")
        plt.savefig(plot_path, dpi=150)
        plt.close()
        
        print(f"Saved comparison plot to: {plot_path}")
    
    def plot_feature_importance(self, X_train, output_path="outputs/models"):
        """Plot feature importance for tree-based models"""
        os.makedirs(output_path, exist_ok=True)
        
        if self.best_model_name in ['XGBoost', 'Random Forest', 'Gradient Boosting']:
            importance = self.best_model.feature_importances_
            features = X_train.columns
            
            # Sort by importance
            indices = np.argsort(importance)[::-1]
            
            fig, ax = plt.subplots(figsize=(10, 8))
            ax.barh(range(len(importance)), importance[indices])
            ax.set_yticks(range(len(importance)))
            ax.set_yticklabels([features[i] for i in indices])
            ax.set_xlabel('Feature Importance')
            ax.set_title(f'{self.best_model_name} Feature Importance')
            
            plt.tight_layout()
            
            plot_path = os.path.join(output_path, "feature_importance.png")
            plt.savefig(plot_path, dpi=150)
            plt.close()
            
            print(f"Saved feature importance plot to: {plot_path}")
    
    def save_model(self, output_path="outputs/models"):
        """Save the best model"""
        os.makedirs(output_path, exist_ok=True)
        
        model_path = os.path.join(output_path, f"best_model_{self.best_model_name.lower().replace(' ', '_')}.joblib")
        joblib.dump(self.best_model, model_path)
        
        print(f"Saved best model to: {model_path}")
        return model_path
    
    def save_results(self, results_df, output_path="outputs/models"):
        """Save comparison results to CSV"""
        os.makedirs(output_path, exist_ok=True)
        
        results_path = os.path.join(output_path, "model_comparison_results.csv")
        results_df.to_csv(results_path, index=False)
        
        print(f"Saved results to: {results_path}")
        return results_path
    
    def run_training(self, input_path, output_path="outputs/models"):
        """
        Run complete training pipeline
        
        Parameters:
        -----------
        input_path : str
            Path to features CSV
        output_path : str
            Directory to save outputs
            
        Returns:
        --------
        pd.DataFrame
            Model comparison results
        """
        print("\n" + "="*50)
        print("Starting Model Training Pipeline")
        print("="*50)
        
        # Load data
        df = self.load_data(input_path)
        
        # Prepare data
        X_train, X_test, y_train, y_test = self.prepare_data(df)
        
        # Train and evaluate all models
        results_df = self.train_all_models(X_train, X_test, y_train, y_test)
        
        # Generate visualizations
        self.plot_comparison(results_df, output_path)
        self.plot_feature_importance(X_train, output_path)
        
        # Save outputs
        self.save_model(output_path)
        self.save_results(results_df, output_path)
        
        print("\n" + "="*50)
        print("Model Training Pipeline Complete!")
        print("="*50)
        
        return results_df


# For direct execution
if __name__ == "__main__":
    trainer = ModelTrainer()
    results = trainer.run_training("data/processed/windturbine_features.csv")
    print("\nFinal Results:")
    print(results)
