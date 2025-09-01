"""
Data utilities for FlexTrack Challenge 2025.
"""

import yaml
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, Any, List, Optional
import logging

logger = logging.getLogger(__name__)

def load_config(config_path: str) -> Dict[str, Any]:
    """Load configuration from YAML file.
    
    Args:
        config_path: Path to configuration file
        
    Returns:
        Configuration dictionary
    """
    try:
        with open(config_path, 'r') as file:
            config = yaml.safe_load(file)
        logger.info(f"Configuration loaded from {config_path}")
        return config
    except FileNotFoundError:
        logger.error(f"Configuration file not found: {config_path}")
        raise
    except yaml.YAMLError as e:
        logger.error(f"Error parsing configuration file: {e}")
        raise

def validate_data(df: pd.DataFrame) -> bool:
    """Validate data quality and structure.
    
    Args:
        df: DataFrame to validate
        
    Returns:
        True if validation passes, raises exception otherwise
    """
    logger.info("Starting data validation...")
    
    # Check for required columns
    required_columns = [
        'Site', 'Timestamp', 'Dry_Bulb_Temperature', 
        'Global_Horizontal_Radiation', 'Building_Power'
    ]
    
    missing_columns = [col for col in required_columns if col not in df.columns]
    if missing_columns:
        raise ValueError(f"Missing required columns: {missing_columns}")
    
    # Check data types
    if 'Timestamp' in df.columns:
        if not pd.api.types.is_datetime64_any_dtype(df['Timestamp']):
            logger.warning("Timestamp column is not datetime type")
    
    # Check for infinite values
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    for col in numeric_cols:
        if np.isinf(df[col]).any():
            logger.warning(f"Found infinite values in column: {col}")
    
    # Check for extreme values
    for col in numeric_cols:
        if col == 'Demand_Response_Flag':
            # Check if values are in expected range (-1, 0, 1)
            unique_values = df[col].unique()
            if not all(val in [-1, 0, 1] for val in unique_values if pd.notna(val)):
                logger.warning(f"Unexpected values in Demand_Response_Flag: {unique_values}")
        else:
            # Check for extreme values (beyond 3 standard deviations)
            mean_val = df[col].mean()
            std_val = df[col].std()
            extreme_mask = (df[col] < mean_val - 3 * std_val) | (df[col] > mean_val + 3 * std_val)
            if extreme_mask.any():
                logger.warning(f"Found {extreme_mask.sum()} extreme values in column: {col}")
    
    # Check for duplicate timestamps per site
    if 'Site' in df.columns and 'Timestamp' in df.columns:
        duplicates = df.groupby(['Site', 'Timestamp']).size()
        if (duplicates > 1).any():
            logger.warning("Found duplicate timestamps per site")
    
    logger.info("Data validation completed successfully")
    return True

def calculate_geometric_mean_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Calculate Geometric Mean Score for classification.
    
    Geometric Mean Score = sqrt(TPR * TNR)
    where TPR = TP / (TP + FN) and TNR = TN / (TN + FP)
    
    Args:
        y_true: True labels
        y_pred: Predicted labels
        
    Returns:
        Geometric mean score
    """
    from sklearn.metrics import confusion_matrix
    
    # Calculate confusion matrix
    cm = confusion_matrix(y_true, y_pred)
    
    # For multi-class, we need to handle each class separately
    if len(np.unique(y_true)) > 2:
        # Calculate one-vs-rest for each class
        scores = []
        for class_label in np.unique(y_true):
            # Create binary labels for current class
            y_true_binary = (y_true == class_label).astype(int)
            y_pred_binary = (y_pred == class_label).astype(int)
            
            # Calculate confusion matrix for binary case
            cm_binary = confusion_matrix(y_true_binary, y_pred_binary)
            
            if cm_binary.shape == (2, 2):
                tn, fp, fn, tp = cm_binary.ravel()
                
                # Calculate TPR and TNR
                tpr = tp / (tp + fn) if (tp + fn) > 0 else 0
                tnr = tn / (tn + fp) if (tn + fp) > 0 else 0
                
                # Calculate geometric mean for this class
                gmean = np.sqrt(tpr * tnr)
                scores.append(gmean)
            else:
                scores.append(0.0)
        
        # Return mean of geometric means across all classes
        return np.mean(scores)
    else:
        # Binary classification
        if cm.shape == (2, 2):
            tn, fp, fn, tp = cm.ravel()
            
            # Calculate TPR and TNR
            tpr = tp / (tp + fn) if (tp + fn) > 0 else 0
            tnr = tn / (tn + fp) if (tn + fp) > 0 else 0
            
            # Calculate geometric mean
            return np.sqrt(tpr * tnr)
        else:
            return 0.0

def prepare_submission_format(
    site: str,
    timestamps: List[str],
    predictions: np.ndarray,
    output_path: str
) -> pd.DataFrame:
    """Prepare submission in the required format.
    
    Args:
        site: Site identifier
        timestamps: List of timestamps
        predictions: Predicted demand response flags
        output_path: Path to save submission file
        
    Returns:
        DataFrame in submission format
    """
    submission_df = pd.DataFrame({
        'Site': site,
        'Timestamp': timestamps,
        'Demand_Response_Flag': predictions
    })
    
    # Save to CSV
    submission_df.to_csv(output_path, index=False)
    logger.info(f"Submission saved to {output_path}")
    
    return submission_df

def load_processed_data(data_path: str) -> pd.DataFrame:
    """Load processed data from file.
    
    Args:
        data_path: Path to processed data file
        
    Returns:
        Loaded DataFrame
    """
    try:
        df = pd.read_csv(data_path)
        logger.info(f"Loaded processed data from {data_path}: {len(df)} rows")
        return df
    except Exception as e:
        logger.error(f"Error loading processed data: {e}")
        raise
