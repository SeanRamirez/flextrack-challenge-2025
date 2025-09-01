"""
Model training script for FlexTrack Challenge 2025 - Task 1 (Classification).

This script handles:
- Loading processed data
- Feature selection and preprocessing
- Model training with cross-validation
- Hyperparameter optimization
- Model evaluation and saving
"""

import os
import sys
import logging
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, List, Tuple, Any
import joblib
import yaml
from datetime import datetime

# Add src to path for imports
sys.path.append(str(Path(__file__).parent.parent))

from utils.logging_config import setup_logging
from utils.data_utils import load_config, calculate_geometric_mean_score
from sklearn.model_selection import TimeSeriesSplit, cross_val_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.metrics import classification_report, confusion_matrix, f1_score
import xgboost as xgb
import lightgbm as lgb
from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import RandomUnderSampler
from imblearn.combine import SMOTEENN

# Setup logging
logger = setup_logging(__name__)

class FlexTrackModelTrainer:
    """Model trainer for FlexTrack Challenge classification task."""
    
    def __init__(self, config_path: str = "../../config/config.yaml"):
        """Initialize the model trainer.
        
        Args:
            config_path: Path to configuration file
        """
        self.config = load_config(config_path)
        self.models_dir = Path(self.config['models']['model_dir'])
        self.results_dir = Path(self.config['models']['results_dir'])
        
        # Create directories
        self.models_dir.mkdir(parents=True, exist_ok=True)
        self.results_dir.mkdir(parents=True, exist_ok=True)
        
        # Initialize models
        self.models = {}
        self.scalers = {}
        self.feature_names = []
        
        logger.info("FlexTrackModelTrainer initialized")
    
    def load_data(self, data_path: str) -> pd.DataFrame:
        """Load processed data.
        
        Args:
            data_path: Path to processed data file
            
        Returns:
            Loaded DataFrame
        """
        try:
            df = pd.read_csv(data_path)
            logger.info(f"Loaded data from {data_path}: {len(df)} rows")
            return df
        except Exception as e:
            logger.error(f"Error loading data: {e}")
            raise
    
    def prepare_features(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
        """Prepare features and target for training.
        
        Args:
            df: Input DataFrame
            
        Returns:
            Tuple of (features, target)
        """
        logger.info("Preparing features and target...")
        
        # Get target variable
        target_col = self.config['classification']['target_col']
        if target_col not in df.columns:
            raise ValueError(f"Target column '{target_col}' not found in data")
        
        y = df[target_col].copy()
        
        # Select feature columns
        feature_cols = []
        
        # Basic features
        basic_features = self.config['classification']['feature_cols']
        feature_cols.extend([col for col in basic_features if col in df.columns])
        
        # Time features
        time_features = self.config['classification']['time_features']
        feature_cols.extend([col for col in time_features if col in df.columns])
        
        # Lag features
        lag_config = self.config['classification']['lag_features']
        for lag_type, lags in lag_config.items():
            for lag in lags:
                col_name = f"{lag_type.replace('_lags', '')}_lag_{lag}"
                if col_name in df.columns:
                    feature_cols.append(col_name)
        
        # Rolling features
        rolling_config = self.config['classification']['rolling_windows']
        stats = self.config['classification']['rolling_stats']
        for var_type, windows in rolling_config.items():
            for window in windows:
                for stat in stats:
                    col_name = f"{var_type.replace('_windows', '')}_{stat}_{window}"
                    if col_name in df.columns:
                        feature_cols.append(col_name)
        
        # Additional engineered features
        additional_features = [
            'hour_sin', 'hour_cos', 'day_sin', 'day_cos',
            'temp_radiation_interaction', 'power_per_temp', 'power_per_radiation'
        ]
        feature_cols.extend([col for col in additional_features if col in df.columns])
        
        # Remove any columns that don't exist
        available_features = [col for col in feature_cols if col in df.columns]
        missing_features = [col for col in feature_cols if col not in df.columns]
        
        if missing_features:
            logger.warning(f"Missing features: {missing_features}")
        
        X = df[available_features].copy()
        self.feature_names = available_features
        
        # Handle missing values in features
        X = X.fillna(X.median())
        
        logger.info(f"Prepared {len(available_features)} features for training")
        logger.info(f"Target distribution: {y.value_counts().to_dict()}")
        
        return X, y
    
    def handle_class_imbalance(self, X: pd.DataFrame, y: pd.Series) -> Tuple[pd.DataFrame, pd.Series]:
        """Handle class imbalance in the dataset.
        
        Args:
            X: Feature matrix
            y: Target series
            
        Returns:
            Balanced feature matrix and target
        """
        logger.info("Handling class imbalance...")
        
        # Check class distribution
        class_counts = y.value_counts()
        logger.info(f"Original class distribution: {class_counts.to_dict()}")
        
        # Use SMOTE for oversampling
        try:
            smote = SMOTE(random_state=42, k_neighbors=3)
            X_resampled, y_resampled = smote.fit_resample(X, y)
            
            logger.info(f"After SMOTE - class distribution: {y_resampled.value_counts().to_dict()}")
            return X_resampled, y_resampled
        except Exception as e:
            logger.warning(f"SMOTE failed: {e}. Using original data.")
            return X, y
    
    def scale_features(self, X: pd.DataFrame, fit: bool = True) -> pd.DataFrame:
        """Scale features using robust scaling.
        
        Args:
            X: Feature matrix
            fit: Whether to fit the scaler
            
        Returns:
            Scaled feature matrix
        """
        if fit:
            scaler = RobustScaler()
            X_scaled = scaler.fit_transform(X)
            self.scalers['robust'] = scaler
        else:
            X_scaled = self.scalers['robust'].transform(X)
        
        return pd.DataFrame(X_scaled, columns=X.columns, index=X.index)
    
    def initialize_models(self) -> Dict[str, Any]:
        """Initialize models with configuration parameters.
        
        Returns:
            Dictionary of initialized models
        """
        logger.info("Initializing models...")
        
        models = {}
        
        # Random Forest
        rf_params = self.config['models']['random_forest']
        models['random_forest'] = RandomForestClassifier(**rf_params)
        
        # XGBoost
        xgb_params = self.config['models']['xgboost']
        models['xgboost'] = xgb.XGBClassifier(**xgb_params)
        
        # LightGBM
        lgb_params = self.config['models']['lightgbm']
        models['lightgbm'] = lgb.LGBMClassifier(**lgb_params)
        
        logger.info(f"Initialized {len(models)} models")
        return models
    
    def train_models(self, X: pd.DataFrame, y: pd.Series) -> Dict[str, Any]:
        """Train all models with cross-validation.
        
        Args:
            X: Feature matrix
            y: Target series
            
        Returns:
            Dictionary of trained models and results
        """
        logger.info("Starting model training...")
        
        # Initialize models
        self.models = self.initialize_models()
        
        # Time series cross-validation
        tscv = TimeSeriesSplit(n_splits=self.config['cv']['n_splits'])
        
        results = {}
        
        for name, model in self.models.items():
            logger.info(f"Training {name}...")
            
            # Cross-validation scores
            cv_scores = []
            f1_scores = []
            
            for fold, (train_idx, val_idx) in enumerate(tscv.split(X)):
                X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
                y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]
                
                # Scale features
                X_train_scaled = self.scale_features(X_train, fit=(fold == 0))
                X_val_scaled = self.scale_features(X_val, fit=False)
                
                # Train model
                model.fit(X_train_scaled, y_train)
                
                # Predictions
                y_pred = model.predict(X_val_scaled)
                
                # Calculate metrics
                gmean_score = calculate_geometric_mean_score(y_val.values, y_pred)
                f1 = f1_score(y_val, y_pred, average='weighted')
                
                cv_scores.append(gmean_score)
                f1_scores.append(f1)
                
                logger.info(f"  Fold {fold + 1}: GMean={gmean_score:.4f}, F1={f1:.4f}")
            
            # Store results
            results[name] = {
                'model': model,
                'cv_gmean_mean': np.mean(cv_scores),
                'cv_gmean_std': np.std(cv_scores),
                'cv_f1_mean': np.mean(f1_scores),
                'cv_f1_std': np.std(f1_scores),
                'cv_scores': cv_scores,
                'f1_scores': f1_scores
            }
            
            logger.info(f"{name} - CV GMean: {np.mean(cv_scores):.4f} ± {np.std(cv_scores):.4f}")
            logger.info(f"{name} - CV F1: {np.mean(f1_scores):.4f} ± {np.std(f1_scores):.4f}")
        
        return results
    
    def save_models(self, results: Dict[str, Any]) -> None:
        """Save trained models and results.
        
        Args:
            results: Training results dictionary
        """
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # Save best model
        best_model_name = max(results.keys(), key=lambda k: results[k]['cv_gmean_mean'])
        best_model = results[best_model_name]['model']
        
        model_file = self.models_dir / f"best_model_{timestamp}.joblib"
        joblib.dump(best_model, model_file)
        logger.info(f"Saved best model ({best_model_name}) to {model_file}")
        
        # Save scaler
        scaler_file = self.models_dir / f"scaler_{timestamp}.joblib"
        joblib.dump(self.scalers['robust'], scaler_file)
        logger.info(f"Saved scaler to {scaler_file}")
        
        # Save feature names
        feature_file = self.models_dir / f"feature_names_{timestamp}.txt"
        with open(feature_file, 'w') as f:
            for feature in self.feature_names:
                f.write(f"{feature}\n")
        logger.info(f"Saved feature names to {feature_file}")
        
        # Save results
        results_file = self.results_dir / f"training_results_{timestamp}.yaml"
        results_summary = {}
        for name, result in results.items():
            results_summary[name] = {
                'cv_gmean_mean': float(result['cv_gmean_mean']),
                'cv_gmean_std': float(result['cv_gmean_std']),
                'cv_f1_mean': float(result['cv_f1_mean']),
                'cv_f1_std': float(result['cv_f1_std'])
            }
        
        with open(results_file, 'w') as f:
            yaml.dump(results_summary, f)
        logger.info(f"Saved training results to {results_file}")
    
    def train_pipeline(self, data_path: str) -> Dict[str, Any]:
        """Complete training pipeline.
        
        Args:
            data_path: Path to processed data
            
        Returns:
            Training results
        """
        logger.info("Starting complete training pipeline...")
        
        # Load data
        df = self.load_data(data_path)
        
        # Prepare features
        X, y = self.prepare_features(df)
        
        # Handle class imbalance
        X_balanced, y_balanced = self.handle_class_imbalance(X, y)
        
        # Train models
        results = self.train_models(X_balanced, y_balanced)
        
        # Save models and results
        self.save_models(results)
        
        logger.info("Training pipeline completed successfully")
        return results

def main():
    """Main function to run the training pipeline."""
    # Initialize trainer
    trainer = FlexTrackModelTrainer()
    
    # Path to processed data (update based on your data location)
    data_path = "../../data/processed/combined_processed_data.csv"
    
    # Run training pipeline
    results = trainer.train_pipeline(data_path)
    
    # Print summary
    print("\n" + "="*50)
    print("TRAINING RESULTS SUMMARY")
    print("="*50)
    for name, result in results.items():
        print(f"{name.upper()}:")
        print(f"  Geometric Mean Score: {result['cv_gmean_mean']:.4f} ± {result['cv_gmean_std']:.4f}")
        print(f"  F1 Score: {result['cv_f1_mean']:.4f} ± {result['cv_f1_std']:.4f}")
        print()
    
    return results

if __name__ == "__main__":
    main()
