import pandas as pd
import numpy as np
import os
from pathlib import Path
import json
from src.utils import setup_logger, get_data_dir, get_model_dir

logger = setup_logger("data_preprocessing")

class DataPipeline:
    def __init__(self, data_dir: Path = None, model_dir: Path = None):
        self.data_dir = data_dir or get_data_dir()
        self.model_dir = model_dir or get_model_dir()
        self.metadata_path = self.model_dir / "preprocessing_metadata.json"
        
    def load_raw_data(self):
        """
        Load train, stores, and features datasets from the data directory.
        """
        logger.info("Loading raw CSV files...")
        
        train_path = self.data_dir / "train.csv"
        stores_path = self.data_dir / "stores.csv"
        features_path = self.data_dir / "features.csv"
        
        if not (train_path.exists() and stores_path.exists() and features_path.exists()):
            raise FileNotFoundError(
                f"Required data files not found in {self.data_dir}. "
                "Ensure train.csv, stores.csv, and features.csv are present."
            )
            
        train = pd.read_csv(train_path)
        stores = pd.read_csv(stores_path)
        features = pd.read_csv(features_path)
        
        logger.info(f"Loaded train shape: {train.shape}")
        logger.info(f"Loaded stores shape: {stores.shape}")
        logger.info(f"Loaded features shape: {features.shape}")
        
        return train, stores, features
        
    def merge_datasets(self, train: pd.DataFrame, stores: pd.DataFrame, features: pd.DataFrame) -> pd.DataFrame:
        """
        Merge train sales with store characteristics and regional features.
        """
        logger.info("Merging datasets...")
        
        # Parse dates to ensure alignment
        train['Date'] = pd.to_datetime(train['Date'])
        features['Date'] = pd.to_datetime(features['Date'])
        
        # Merge train and stores on Store
        df = pd.merge(train, stores, on='Store', how='left')
        
        # Merge with features on Store and Date. 
        # Note: both train and features have IsHoliday, so we merge on Store, Date, and IsHoliday
        df = pd.merge(df, features, on=['Store', 'Date', 'IsHoliday'], how='left')
        
        logger.info(f"Merged dataset shape: {df.shape}")
        return df

    def handle_missing_values(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Enterprise imputation logic for missing values:
        - Markdown columns are NaN before Nov 2011; fill with 0.0 (no promotion).
        - CPI and Unemployment are forward-filled per Store, then overall mean if missing.
        """
        logger.info("Handling missing values...")
        
        df = df.copy()
        
        # Impute Markdown columns with 0.0
        markdown_cols = ['MarkDown1', 'MarkDown2', 'MarkDown3', 'MarkDown4', 'MarkDown5']
        for col in markdown_cols:
            if col in df.columns:
                df[col] = df[col].fillna(0.0)
                
        # Forward fill and backward fill macro features within each Store group
        macro_cols = ['CPI', 'Unemployment', 'Temperature', 'Fuel_Price']
        for col in macro_cols:
            if col in df.columns:
                df[col] = df.groupby('Store')[col].transform(lambda x: x.ffill().bfill())
                # Global fallback if still missing (e.g. entire store missing, though rare)
                df[col] = df[col].fillna(df[col].mean())
                
        # Validate that no missing values remain in essential columns
        null_counts = df.isnull().sum()
        logger.info(f"Remaining null counts:\n{null_counts[null_counts > 0]}")
        
        return df

    def engineer_time_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Extract date-based features for time series forecasting.
        """
        logger.info("Engineering temporal features...")
        df = df.copy()
        
        df['Year'] = df['Date'].dt.year
        df['Month'] = df['Date'].dt.month
        df['Week'] = df['Date'].dt.isocalendar().week.astype(int)
        df['Day'] = df['Date'].dt.day
        df['DayOfWeek'] = df['Date'].dt.dayofweek
        df['DayOfYear'] = df['Date'].dt.dayofyear
        
        # Encode IsHoliday as binary numeric
        df['IsHoliday'] = df['IsHoliday'].astype(int)
        
        return df

    def engineer_lag_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Generate year-over-year seasonal lag features (52 weeks, 53 weeks)
        and rolling seasonal metrics. This solves the demand forecasting problem
        for future 30/90 days without causing data leakage.
        """
        logger.info("Engineering seasonal lag features...")
        df = df.copy()
        
        # Sort by Store, Dept, and Date to ensure correct lag calculations
        df = df.sort_values(by=['Store', 'Dept', 'Date']).reset_index(drop=True)
        
        # Calculate lags per Store and Dept
        # Lag 52: Sales from 52 weeks (1 year) ago
        # Lag 53: Sales from 53 weeks ago (to capture offsets in holiday timings)
        group = df.groupby(['Store', 'Dept'])
        
        df['Weekly_Sales_lag_52'] = group['Weekly_Sales'].shift(52)
        df['Weekly_Sales_lag_53'] = group['Weekly_Sales'].shift(53)
        
        # Rolling mean of the lag 52 (past 4 weeks of lag-52 sales)
        # We need to shift lag_52 by 0, 1, 2, 3 weeks, then average.
        # This is safe because it uses only lag >= 52
        df['Weekly_Sales_lag_52_rolling_mean_4'] = (
            df['Weekly_Sales_lag_52'] + 
            group['Weekly_Sales'].shift(53) + 
            group['Weekly_Sales'].shift(54) + 
            group['Weekly_Sales'].shift(55)
        ) / 4.0
        
        # Drop rows where lag 52 is NaN (the first 52 weeks of history)
        # This keeps a high-quality dataset where all engineered features are present
        pre_drop_shape = df.shape
        df = df.dropna(subset=['Weekly_Sales_lag_52', 'Weekly_Sales_lag_53', 'Weekly_Sales_lag_52_rolling_mean_4']).reset_index(drop=True)
        logger.info(f"Dropped early rows due to lags. Shape transition: {pre_drop_shape} -> {df.shape}")
        
        return df

    def encode_categorical_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Encode categorical columns. Store type is mapped ordinally.
        """
        logger.info("Encoding categorical attributes...")
        df = df.copy()
        
        # Store Type: A is largest, B medium, C smallest. Map ordinally.
        type_mapping = {'A': 3, 'B': 2, 'C': 1}
        df['Type_Encoded'] = df['Type'].map(type_mapping).fillna(0)
        
        # Keep track of categories
        metadata = {
            "type_mapping": type_mapping,
            "features_list": [
                'Store', 'Dept', 'Size', 'IsHoliday', 'Temperature', 'Fuel_Price', 
                'MarkDown1', 'MarkDown2', 'MarkDown3', 'MarkDown4', 'MarkDown5', 
                'CPI', 'Unemployment', 'Year', 'Month', 'Week', 'Day', 'DayOfWeek', 
                'Type_Encoded', 'Weekly_Sales_lag_52', 'Weekly_Sales_lag_53', 
                'Weekly_Sales_lag_52_rolling_mean_4'
            ]
        }
        
        # Save metadata for model inference
        self.model_dir.mkdir(exist_ok=True)
        with open(self.metadata_path, 'w') as f:
            json.dump(metadata, f, indent=4)
        logger.info(f"Saved preprocessing metadata to {self.metadata_path}")
        
        return df

    def split_data(self, df: pd.DataFrame):
        """
        Split the dataset chronologically to prevent time-series data leakage.
        Dates range up to 2012-10-26 (about 1.5 years of valid data after dropping first year).
        - Test: Last 2 months (from 2012-08-24 to 2012-10-26)
        - Validation: Prior 2 months (from 2012-06-22 to 2012-08-17)
        - Train: Everything prior to 2012-06-22
        """
        logger.info("Splitting dataset chronologically...")
        
        # Ensure dates are datetime
        df['Date'] = pd.to_datetime(df['Date'])
        max_date = df['Date'].max()
        logger.info(f"Dataset date range: {df['Date'].min().strftime('%Y-%m-%d')} to {max_date.strftime('%Y-%m-%d')}")
        
        # Temporal split thresholds
        test_start = max_date - pd.Timedelta(weeks=9)      # Last 9 weeks
        val_start = test_start - pd.Timedelta(weeks=9)     # Prior 9 weeks
        
        train_df = df[df['Date'] < val_start].copy()
        val_df = df[(df['Date'] >= val_start) & (df['Date'] < test_start)].copy()
        test_df = df[df['Date'] >= test_start].copy()
        
        logger.info(f"Train set: {train_df['Date'].min().strftime('%Y-%m-%d')} to {train_df['Date'].max().strftime('%Y-%m-%d')} (Rows: {train_df.shape[0]})")
        logger.info(f"Validation set: {val_df['Date'].min().strftime('%Y-%m-%d')} to {val_df['Date'].max().strftime('%Y-%m-%d')} (Rows: {val_df.shape[0]})")
        logger.info(f"Test set: {test_df['Date'].min().strftime('%Y-%m-%d')} to {test_df['Date'].max().strftime('%Y-%m-%d')} (Rows: {test_df.shape[0]})")
        
        return train_df, val_df, test_df

    def run_pipeline(self):
        """
        Execute the entire preprocessing pipeline and return split dataframes.
        """
        logger.info("Starting Data Preprocessing Pipeline...")
        
        train, stores, features = self.load_raw_data()
        df = self.merge_datasets(train, stores, features)
        df = self.handle_missing_values(df)
        df = self.engineer_time_features(df)
        df = self.engineer_lag_features(df)
        df = self.encode_categorical_features(df)
        
        train_df, val_df, test_df = self.split_data(df)
        
        logger.info("Data Preprocessing Pipeline completed successfully!")
        return train_df, val_df, test_df

if __name__ == "__main__":
    # Test script execution
    pipeline = DataPipeline()
    train_df, val_df, test_df = pipeline.run_pipeline()
    print("Preprocessing successful!")
    print(f"Train shape: {train_df.shape}, Val shape: {val_df.shape}, Test shape: {test_df.shape}")
