"""
Data processing script for FlexTrack Challenge 2025.

This script handles:
- Loading raw data from various sources
- Data cleaning and preprocessing
- Feature engineering for time-series data
- Saving processed datasets
"""

import os
import sys
import logging
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import yaml
from datetime import datetime, timedelta

# Add src to path for imports
sys.path.append(str(Path(__file__).parent.parent))

from utils.logging_config import setup_logging
from utils.data_utils import load_config, validate_data

# Setup logging
logger = setup_logging(__name__)

class FlexTrackDataProcessor:
    """Data processor for FlexTrack Challenge dataset."""
    
    def __init__(self, config_path: str = "../../config/config.yaml"):
        """Initialize the data processor.
        
        Args:
            config_path: Path to configuration file
        """
        self.config = load_config(config_path)
        self.raw_data_path = Path(self.config['data']['raw_data_path'])
        self.processed_data_path = Path(self.config['data']['processed_data_path'])
        self.interim_data_path = Path(self.config['data']['interim_data_path'])
        
        # Create directories if they don't exist
        self.processed_data_path.mkdir(parents=True, exist_ok=True)
        self.interim_data_path.mkdir(parents=True, exist_ok=True)
        
        logger.info("FlexTrackDataProcessor initialized")
    
    def load_raw_data(self, site: str) -> pd.DataFrame:
        """Load raw data for a specific site.
        
        Args:
            site: Site identifier (e.g., 'Site_A', 'Site_B')
            
        Returns:
            DataFrame with raw data
        """
        # This is a placeholder - you'll need to implement based on actual data format
        # Assuming CSV files with naming convention: {site}_data.csv
        
        file_path = self.raw_data_path / f"{site}_data.csv"
        
        if not file_path.exists():
            logger.warning(f"Raw data file not found: {file_path}")
            # Return empty DataFrame with expected columns
            return pd.DataFrame(columns=[
                'Site', 'Timestamp', 'Dry_Bulb_Temperature', 
                'Global_Horizontal_Radiation', 'Building_Power', 
                'Demand_Response_Flag'
            ])
        
        try:
            df = pd.read_csv(file_path)
            logger.info(f"Loaded raw data for {site}: {len(df)} rows")
            return df
        except Exception as e:
            logger.error(f"Error loading data for {site}: {e}")
            raise
    
    def clean_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """Clean and preprocess the raw data.
        
        Args:
            df: Raw DataFrame
            
        Returns:
            Cleaned DataFrame
        """
        logger.info("Starting data cleaning...")
        
        # Make a copy to avoid modifying original
        df_clean = df.copy()
        
        # Convert timestamp to datetime
        if 'Timestamp' in df_clean.columns:
            df_clean['Timestamp'] = pd.to_datetime(df_clean['Timestamp'])
            df_clean = df_clean.sort_values('Timestamp').reset_index(drop=True)
        
        # Handle missing values
        missing_config = self.config['preprocessing']['missing_values']
        if missing_config['strategy'] == 'interpolate':
            # Interpolate missing values for time series
            numeric_cols = df_clean.select_dtypes(include=[np.number]).columns
            df_clean[numeric_cols] = df_clean[numeric_cols].interpolate(
                method=missing_config['method']
            )
        elif missing_config['strategy'] == 'drop':
            df_clean = df_clean.dropna()
        
        # Handle outliers
        outlier_config = self.config['preprocessing']['outliers']
        if outlier_config['method'] == 'iqr':
            df_clean = self._handle_outliers_iqr(df_clean, outlier_config['threshold'])
        
        # Validate data
        validate_data(df_clean)
        
        logger.info(f"Data cleaning completed. Shape: {df_clean.shape}")
        return df_clean
    
    def _handle_outliers_iqr(self, df: pd.DataFrame, threshold: float) -> pd.DataFrame:
        """Handle outliers using IQR method.
        
        Args:
            df: DataFrame to process
            threshold: IQR multiplier threshold
            
        Returns:
            DataFrame with outliers handled
        """
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        
        for col in numeric_cols:
            if col in ['Demand_Response_Flag']:  # Skip target variable
                continue
                
            Q1 = df[col].quantile(0.25)
            Q3 = df[col].quantile(0.75)
            IQR = Q3 - Q1
            
            lower_bound = Q1 - threshold * IQR
            upper_bound = Q3 + threshold * IQR
            
            # Cap outliers instead of removing
            df[col] = df[col].clip(lower=lower_bound, upper=upper_bound)
        
        return df
    
    def engineer_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Engineer features for time-series classification.
        
        Args:
            df: Cleaned DataFrame
            
        Returns:
            DataFrame with engineered features
        """
        logger.info("Starting feature engineering...")
        
        df_featured = df.copy()
        
        # Time-based features
        if 'Timestamp' in df_featured.columns:
            df_featured = self._add_time_features(df_featured)
        
        # Lag features
        df_featured = self._add_lag_features(df_featured)
        
        # Rolling window features
        df_featured = self._add_rolling_features(df_featured)
        
        # Interaction features
        df_featured = self._add_interaction_features(df_featured)
        
        logger.info(f"Feature engineering completed. Shape: {df_featured.shape}")
        return df_featured
    
    def _add_time_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add time-based features.
        
        Args:
            df: DataFrame with timestamp column
            
        Returns:
            DataFrame with time features added
        """
        df['hour'] = df['Timestamp'].dt.hour
        df['day_of_week'] = df['Timestamp'].dt.dayofweek
        df['month'] = df['Timestamp'].dt.month
        df['day_of_year'] = df['Timestamp'].dt.dayofyear
        
        # Season (Southern Hemisphere)
        df['season'] = df['month'].map({
            12: 'summer', 1: 'summer', 2: 'summer',
            3: 'autumn', 4: 'autumn', 5: 'autumn',
            6: 'winter', 7: 'winter', 8: 'winter',
            9: 'spring', 10: 'spring', 11: 'spring'
        })
        
        # Business hours (8 AM to 6 PM)
        df['is_business_hour'] = ((df['hour'] >= 8) & (df['hour'] <= 18)).astype(int)
        
        # Weekend
        df['is_weekend'] = (df['day_of_week'] >= 5).astype(int)
        
        # Cyclical encoding for hour and day_of_week
        df['hour_sin'] = np.sin(2 * np.pi * df['hour'] / 24)
        df['hour_cos'] = np.cos(2 * np.pi * df['hour'] / 24)
        df['day_sin'] = np.sin(2 * np.pi * df['day_of_week'] / 7)
        df['day_cos'] = np.cos(2 * np.pi * df['day_of_week'] / 7)
        
        return df
    
    def _add_lag_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add lag features for time-series analysis.
        
        Args:
            df: DataFrame to process
            
        Returns:
            DataFrame with lag features
        """
        lag_config = self.config['classification']['lag_features']
        
        # Power lags
        for lag in lag_config['power_lags']:
            df[f'Building_Power_lag_{lag}'] = df['Building_Power'].shift(lag)
        
        # Temperature lags
        for lag in lag_config['temp_lags']:
            df[f'Dry_Bulb_Temperature_lag_{lag}'] = df['Dry_Bulb_Temperature'].shift(lag)
        
        # Radiation lags
        for lag in lag_config['radiation_lags']:
            df[f'Global_Horizontal_Radiation_lag_{lag}'] = df['Global_Horizontal_Radiation'].shift(lag)
        
        return df
    
    def _add_rolling_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add rolling window features.
        
        Args:
            df: DataFrame to process
            
        Returns:
            DataFrame with rolling features
        """
        rolling_config = self.config['classification']['rolling_windows']
        stats = self.config['classification']['rolling_stats']
        
        # Power rolling features
        for window in rolling_config['power_windows']:
            for stat in stats:
                df[f'Building_Power_{stat}_{window}'] = df['Building_Power'].rolling(
                    window=window, min_periods=1
                ).agg(stat)
        
        # Temperature rolling features
        for window in rolling_config['temp_windows']:
            for stat in stats:
                df[f'Dry_Bulb_Temperature_{stat}_{window}'] = df['Dry_Bulb_Temperature'].rolling(
                    window=window, min_periods=1
                ).agg(stat)
        
        # Radiation rolling features
        for window in rolling_config['radiation_windows']:
            for stat in stats:
                df[f'Global_Horizontal_Radiation_{stat}_{window}'] = df['Global_Horizontal_Radiation'].rolling(
                    window=window, min_periods=1
                ).agg(stat)
        
        return df
    
    def _add_interaction_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add interaction features between variables.
        
        Args:
            df: DataFrame to process
            
        Returns:
            DataFrame with interaction features
        """
        # Temperature and radiation interaction
        df['temp_radiation_interaction'] = df['Dry_Bulb_Temperature'] * df['Global_Horizontal_Radiation']
        
        # Power efficiency (power per unit temperature)
        df['power_per_temp'] = df['Building_Power'] / (df['Dry_Bulb_Temperature'] + 1e-8)
        
        # Solar efficiency (power per unit radiation)
        df['power_per_radiation'] = df['Building_Power'] / (df['Global_Horizontal_Radiation'] + 1e-8)
        
        return df
    
    def process_site_data(self, site: str) -> pd.DataFrame:
        """Complete data processing pipeline for a single site.
        
        Args:
            site: Site identifier
            
        Returns:
            Processed DataFrame
        """
        logger.info(f"Processing data for {site}")
        
        # Load raw data
        df_raw = self.load_raw_data(site)
        
        if df_raw.empty:
            logger.warning(f"No data found for {site}")
            return df_raw
        
        # Clean data
        df_clean = self.clean_data(df_raw)
        
        # Engineer features
        df_featured = self.engineer_features(df_clean)
        
        # Save intermediate results
        interim_file = self.interim_data_path / f"{site}_processed.csv"
        df_featured.to_csv(interim_file, index=False)
        logger.info(f"Saved interim data to {interim_file}")
        
        return df_featured
    
    def process_all_sites(self, sites: List[str]) -> Dict[str, pd.DataFrame]:
        """Process data for all sites.
        
        Args:
            sites: List of site identifiers
            
        Returns:
            Dictionary mapping site names to processed DataFrames
        """
        logger.info(f"Processing data for {len(sites)} sites: {sites}")
        
        processed_data = {}
        
        for site in sites:
            try:
                processed_data[site] = self.process_site_data(site)
            except Exception as e:
                logger.error(f"Error processing {site}: {e}")
                continue
        
        # Combine all sites
        if processed_data:
            combined_df = pd.concat(processed_data.values(), ignore_index=True)
            
            # Save combined dataset
            combined_file = self.processed_data_path / "combined_processed_data.csv"
            combined_df.to_csv(combined_file, index=False)
            logger.info(f"Saved combined processed data to {combined_file}")
            
            return processed_data
        else:
            logger.error("No data was successfully processed")
            return {}

def main():
    """Main function to run the data processing pipeline."""
    # Initialize processor
    processor = FlexTrackDataProcessor()
    
    # Define sites (update based on actual data availability)
    sites = ['Site_A', 'Site_B', 'Site_C', 'Site_D']
    
    # Process all sites
    processed_data = processor.process_all_sites(sites)
    
    logger.info("Data processing pipeline completed successfully")
    
    return processed_data

if __name__ == "__main__":
    main()
