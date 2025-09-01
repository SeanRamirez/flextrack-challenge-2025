"""
Prediction script for FlexTrack Challenge 2025 - Task 1 (Classification).

This script handles:
- Loading trained models
- Making predictions on test data
- Generating submission files in the required format
"""

import os
import sys
import logging
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional
import joblib
import yaml
from datetime import datetime

# Add src to path for imports
sys.path.append(str(Path(__file__).parent.parent))

from utils.logging_config import setup_logging
from utils.data_utils import load_config, prepare_submission_format
from src.data.make_dataset import FlexTrackDataProcessor

# Setup logging
logger = setup_logging(__name__)

class FlexTrackPredictor:
    """Predictor for FlexTrack Challenge classification task."""
    
    def __init__(self, config_path: str = "../../config/config.yaml"):
        """Initialize the predictor.
        
        Args:
            config_path: Path to configuration file
        """
        self.config = load_config(config_path)
        self.models_dir = Path(self.config['models']['model_dir'])
        self.submissions_dir = Path(self.config['models']['submissions_dir'])
        
        # Create submissions directory
        self.submissions_dir.mkdir(parents=True, exist_ok=True)
        
        # Initialize components
        self.model = None
        self.scaler = None
        self.feature_names = []
        self.data_processor = FlexTrackDataProcessor(config_path)
        
        logger.info("FlexTrackPredictor initialized")
    
    def load_model(self, model_path: Optional[str] = None) -> None:
        """Load the trained model and associated components.
        
        Args:
            model_path: Path to model file (if None, loads latest)
        """
        if model_path is None:
            # Find the latest model file
            model_files = list(self.models_dir.glob("best_model_*.joblib"))
            if not model_files:
                raise FileNotFoundError("No model files found")
            
            model_path = max(model_files, key=lambda x: x.stat().st_mtime)
        
        # Load model
        self.model = joblib.load(model_path)
        logger.info(f"Loaded model from {model_path}")
        
        # Load scaler
        scaler_files = list(self.models_dir.glob("scaler_*.joblib"))
        if scaler_files:
            scaler_path = max(scaler_files, key=lambda x: x.stat().st_mtime)
            self.scaler = joblib.load(scaler_path)
            logger.info(f"Loaded scaler from {scaler_path}")
        
        # Load feature names
        feature_files = list(self.models_dir.glob("feature_names_*.txt"))
        if feature_files:
            feature_path = max(feature_files, key=lambda x: x.stat().st_mtime)
            with open(feature_path, 'r') as f:
                self.feature_names = [line.strip() for line in f.readlines()]
            logger.info(f"Loaded {len(self.feature_names)} feature names from {feature_path}")
    
    def prepare_test_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Prepare features for test data (same as training).
        
        Args:
            df: Test DataFrame
            
        Returns:
            Feature matrix
        """
        # Use the same feature engineering as training
        df_processed = self.data_processor.engineer_features(df)
        
        # Select only the features used in training
        available_features = [col for col in self.feature_names if col in df_processed.columns]
        missing_features = [col for col in self.feature_names if col not in df_processed.columns]
        
        if missing_features:
            logger.warning(f"Missing features in test data: {missing_features}")
            # Fill missing features with zeros
            for feature in missing_features:
                df_processed[feature] = 0
        
        X = df_processed[available_features].copy()
        
        # Handle missing values
        X = X.fillna(X.median())
        
        logger.info(f"Prepared {len(available_features)} features for prediction")
        return X
    
    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Make predictions using the loaded model.
        
        Args:
            X: Feature matrix
            
        Returns:
            Predictions array
        """
        if self.model is None:
            raise ValueError("Model not loaded. Call load_model() first.")
        
        # Scale features if scaler is available
        if self.scaler is not None:
            X_scaled = self.scaler.transform(X)
        else:
            X_scaled = X
        
        # Make predictions
        predictions = self.model.predict(X_scaled)
        
        logger.info(f"Generated {len(predictions)} predictions")
        return predictions
    
    def generate_submission(self, test_data_path: str, output_name: Optional[str] = None) -> str:
        """Generate submission file for the challenge.
        
        Args:
            test_data_path: Path to test data
            output_name: Name for output file (if None, auto-generated)
            
        Returns:
            Path to generated submission file
        """
        logger.info("Generating submission file...")
        
        # Load test data
        df_test = pd.read_csv(test_data_path)
        logger.info(f"Loaded test data: {len(df_test)} rows")
        
        # Prepare features
        X_test = self.prepare_test_features(df_test)
        
        # Make predictions
        predictions = self.predict(X_test)
        
        # Create submission DataFrame
        submission_df = pd.DataFrame({
            'Site': df_test['Site'],
            'Timestamp': df_test['Timestamp'],
            'Demand_Response_Flag': predictions
        })
        
        # Generate output filename
        if output_name is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            output_name = f"submission_{timestamp}.csv"
        
        output_path = self.submissions_dir / output_name
        
        # Save submission
        submission_df.to_csv(output_path, index=False)
        logger.info(f"Submission saved to {output_path}")
        
        # Print prediction distribution
        prediction_counts = pd.Series(predictions).value_counts().sort_index()
        logger.info(f"Prediction distribution: {prediction_counts.to_dict()}")
        
        return str(output_path)
    
    def predict_site(self, site_data: pd.DataFrame, site_name: str) -> pd.DataFrame:
        """Make predictions for a specific site.
        
        Args:
            site_data: Site data DataFrame
            site_name: Name of the site
            
        Returns:
            DataFrame with predictions
        """
        logger.info(f"Making predictions for {site_name}")
        
        # Prepare features
        X_site = self.prepare_test_features(site_data)
        
        # Make predictions
        predictions = self.predict(X_site)
        
        # Create result DataFrame
        result_df = pd.DataFrame({
            'Site': site_name,
            'Timestamp': site_data['Timestamp'],
            'Demand_Response_Flag': predictions
        })
        
        return result_df

def main():
    """Main function to generate predictions."""
    # Initialize predictor
    predictor = FlexTrackPredictor()
    
    # Load model
    predictor.load_model()
    
    # Path to test data (update based on your data location)
    test_data_path = "../../data/raw/test_data.csv"
    
    # Generate submission
    try:
        submission_path = predictor.generate_submission(test_data_path)
        print(f"\nSubmission generated successfully: {submission_path}")
    except FileNotFoundError:
        print(f"\nTest data file not found: {test_data_path}")
        print("Please update the test_data_path in the script or provide the correct path.")
    
    return submission_path

if __name__ == "__main__":
    main()
