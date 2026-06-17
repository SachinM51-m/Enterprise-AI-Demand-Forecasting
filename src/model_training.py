import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import joblib
import json
from pathlib import Path
from src.utils import setup_logger, get_model_dir
from src.data_preprocessing import DataPipeline

logger = setup_logger("model_training")

class ModelTrainer:
    def __init__(self, model_dir: Path = None):
        self.model_dir = model_dir or get_model_dir()
        self.model_path = self.model_dir / "demand_forecast_model.pkl"
        self.metadata_path = self.model_dir / "preprocessing_metadata.json"
        self.metrics_path = self.model_dir / "evaluation_metrics.json"
        
    def calculate_wmae(self, y_true: pd.Series, y_pred: np.ndarray, is_holiday: pd.Series) -> float:
        """
        Calculate Weighted Mean Absolute Error (WMAE).
        Holidays are weighted 5x, regular weeks 1x.
        """
        weights = is_holiday.map(lambda x: 5 if x == 1 else 1)
        absolute_errors = np.abs(y_true - y_pred)
        wmae = np.sum(weights * absolute_errors) / np.sum(weights)
        return float(wmae)

    def train_and_evaluate(self):
        """
        Run preprocessing, train XGBoost model, evaluate metrics, and save artifacts.
        """
        logger.info("Initializing Data Preprocessing...")
        pipeline = DataPipeline()
        train_df, val_df, test_df = pipeline.run_pipeline()
        
        # Load feature list from metadata
        with open(self.metadata_path, 'r') as f:
            metadata = json.load(f)
        features = metadata['features_list']
        
        logger.info(f"Features used for training ({len(features)}): {features}")
        
        # Split features and target
        X_train, y_train = train_df[features], train_df['Weekly_Sales']
        X_val, y_val = val_df[features], val_df['Weekly_Sales']
        X_test, y_test = test_df[features], test_df['Weekly_Sales']
        
        # Train high-performance XGBoost Regressor
        logger.info("Training XGBoost Regressor model...")
        model = xgb.XGBRegressor(
            n_estimators=150,
            max_depth=7,
            learning_rate=0.1,
            random_state=42,
            n_jobs=-1,
            subsample=0.8,
            colsample_bytree=0.8,
            early_stopping_rounds=15
        )
        
        model.fit(
            X_train, y_train,
            eval_set=[(X_val, y_val)],
            verbose=False
        )
        logger.info("Model training completed successfully!")
        
        # Predict on validation and test sets
        logger.info("Evaluating model metrics...")
        y_val_pred = model.predict(X_val)
        y_test_pred = model.predict(X_test)
        
        # Ensure no negative predictions (sales cannot be negative)
        y_val_pred = np.clip(y_val_pred, 0, None)
        y_test_pred = np.clip(y_test_pred, 0, None)
        
        # Calculate standard metrics
        metrics = {
            "validation": {
                "MAE": float(mean_absolute_error(y_val, y_val_pred)),
                "RMSE": float(np.sqrt(mean_squared_error(y_val, y_val_pred))),
                "R2": float(r2_score(y_val, y_val_pred)),
                "WMAE": self.calculate_wmae(y_val, y_val_pred, X_val['IsHoliday'])
            },
            "test": {
                "MAE": float(mean_absolute_error(y_test, y_test_pred)),
                "RMSE": float(np.sqrt(mean_squared_error(y_test, y_test_pred))),
                "R2": float(r2_score(y_test, y_test_pred)),
                "WMAE": self.calculate_wmae(y_test, y_test_pred, X_test['IsHoliday'])
            }
        }
        
        logger.info(f"Validation Metrics: MAE={metrics['validation']['MAE']:.2f}, WMAE={metrics['validation']['WMAE']:.2f}, R2={metrics['validation']['R2']:.4f}")
        logger.info(f"Test Metrics: MAE={metrics['test']['MAE']:.2f}, WMAE={metrics['test']['WMAE']:.2f}, R2={metrics['test']['R2']:.4f}")
        
        # Save metrics to JSON
        with open(self.metrics_path, 'w') as f:
            json.dump(metrics, f, indent=4)
        logger.info(f"Saved metrics to {self.metrics_path}")
        
        # Analyze feature importance
        importances = model.feature_importances_
        feature_importance_df = pd.DataFrame({
            'Feature': features,
            'Importance': importances
        }).sort_values(by='Importance', ascending=False)
        
        feature_importance_path = self.model_dir / "feature_importance.csv"
        feature_importance_df.to_csv(feature_importance_path, index=False)
        logger.info(f"Saved feature importances to {feature_importance_path}")
        
        # Save model binary
        joblib.dump(model, self.model_path)
        logger.info(f"Saved trained model binary to {self.model_path}")
        
        # Save predictions on test dataset for UI dashboard demonstration
        # Keep Date, Store, Dept, Actual Sales, and Predicted Sales
        predictions_output = test_df[['Date', 'Store', 'Dept', 'Weekly_Sales', 'IsHoliday']].copy()
        predictions_output['Predicted_Sales'] = y_test_pred
        
        predictions_path = self.model_dir / "validation_results.csv"
        predictions_output.to_csv(predictions_path, index=False)
        logger.info(f"Saved test predictions results to {predictions_path}")
        
        # Save validation dataset standard deviation of sales (used as demand sigma in safety stock)
        # We save this per Store-Dept to calculate Safety Stock properly in Streamlit/inference!
        std_devs = train_df.groupby(['Store', 'Dept'])['Weekly_Sales'].std().reset_index()
        std_devs.rename(columns={'Weekly_Sales': 'Sales_Std_Dev'}, inplace=True)
        # Handle cases with only 1 sample or NaN std dev
        global_std = train_df['Weekly_Sales'].std()
        std_devs['Sales_Std_Dev'] = std_devs['Sales_Std_Dev'].fillna(global_std)
        std_devs_path = self.model_dir / "store_dept_std_devs.csv"
        std_devs.to_csv(std_devs_path, index=False)
        logger.info(f"Saved store/dept sales std devs to {std_devs_path}")
        
        # Save historical weekly sales averages for warm start / inventory planning fallback
        weekly_averages = train_df.groupby(['Store', 'Dept'])['Weekly_Sales'].mean().reset_index()
        weekly_averages.rename(columns={'Weekly_Sales': 'Average_Weekly_Sales'}, inplace=True)
        weekly_averages_path = self.model_dir / "store_dept_averages.csv"
        weekly_averages.to_csv(weekly_averages_path, index=False)
        logger.info(f"Saved store/dept sales averages to {weekly_averages_path}")

        logger.info("Model Training pipeline run complete!")
        return metrics

if __name__ == "__main__":
    trainer = ModelTrainer()
    metrics = trainer.train_and_evaluate()
    print("Training successful!")
