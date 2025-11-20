import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
import json
import os

class DiabetesETL:
    def __init__(self, input_path, output_dir='data/processed', quarantine_dir='data/quarantine'):
        """
        Initialize ETL pipeline
        
        Args:
            input_path: Path to raw CSV file
            output_dir: Directory for processed data
            quarantine_dir: Directory for invalid records
        """
        self.input_path = input_path
        self.output_dir = output_dir
        self.quarantine_dir = quarantine_dir
        
        # Create directories
        os.makedirs(output_dir, exist_ok=True)
        os.makedirs(quarantine_dir, exist_ok=True)
        
        # Define expected schema
        self.schema = {
            'gender': str,
            'age': float,
            'hypertension': int,
            'heart_disease': int,
            'smoking_history': str,
            'bmi': float,
            'HbA1c_level': float,
            'blood_glucose_level': float,
            'diabetes': int
        }
        
        self.valid_records = []
        self.invalid_records = []
        
    def validate_schema(self, df):
        """
        Validate dataset schema
        
        Returns:
            tuple: (valid_df, invalid_df)
        """
        print("🔍 Validating schema...")
        
        # Check required columns
        required_cols = set(self.schema.keys())
        actual_cols = set(df.columns)
        
        if not required_cols.issubset(actual_cols):
            missing = required_cols - actual_cols
            raise ValueError(f"Missing required columns: {missing}")
        
        # Validate each row
        valid_rows = []
        invalid_rows = []
        
        for idx, row in df.iterrows():
            is_valid, errors = self._validate_row(row)
            
            if is_valid:
                valid_rows.append(row)
            else:
                row_dict = row.to_dict()
                row_dict['validation_errors'] = '; '.join(errors)
                invalid_rows.append(row_dict)
        
        valid_df = pd.DataFrame(valid_rows)
        invalid_df = pd.DataFrame(invalid_rows)
        
        print(f"✅ Valid records: {len(valid_df)}")
        print(f"❌ Invalid records: {len(invalid_df)}")
        
        return valid_df, invalid_df
    
    def _validate_row(self, row):
        """
        Validate individual row
        
        Returns:
            tuple: (is_valid, error_messages)
        """
        errors = []
        
        # Age validation
        if not (0 <= row['age'] <= 120):
            errors.append(f"Invalid age: {row['age']}")
        
        # BMI validation
        if not (10 <= row['bmi'] <= 70):
            errors.append(f"Invalid BMI: {row['bmi']}")
        
        # HbA1c validation
        if not (3 <= row['HbA1c_level'] <= 15):
            errors.append(f"Invalid HbA1c: {row['HbA1c_level']}")
        
        # Blood glucose validation
        if not (50 <= row['blood_glucose_level'] <= 400):
            errors.append(f"Invalid blood glucose: {row['blood_glucose_level']}")
        
        # Binary fields validation
        if row['hypertension'] not in [0, 1]:
            errors.append(f"Invalid hypertension: {row['hypertension']}")
        
        if row['heart_disease'] not in [0, 1]:
            errors.append(f"Invalid heart_disease: {row['heart_disease']}")
        
        if row['diabetes'] not in [0, 1]:
            errors.append(f"Invalid diabetes: {row['diabetes']}")
        
        # Gender validation
        if row['gender'] not in ['Male', 'Female', 'Other']:
            errors.append(f"Invalid gender: {row['gender']}")
        
        # Smoking history validation
        valid_smoking = ['never', 'former', 'current', 'not current', 'ever', 'No Info']
        if row['smoking_history'] not in valid_smoking:
            errors.append(f"Invalid smoking_history: {row['smoking_history']}")
        
        return len(errors) == 0, errors
    
    def clean_data(self, df):
        """
        Clean and standardize data
        
        Returns:
            DataFrame: Cleaned data
        """
        print("🧹 Cleaning data...")
        
        df_clean = df.copy()
        
        # Handle missing values
        # For numeric columns: fill with median
        numeric_cols = ['age', 'bmi', 'HbA1c_level', 'blood_glucose_level']
        for col in numeric_cols:
            if df_clean[col].isnull().any():
                median_val = df_clean[col].median()
                df_clean[col].fillna(median_val, inplace=True)
                print(f"  Filled {col} missing values with median: {median_val:.2f}")
        
        # For categorical: fill with mode
        categorical_cols = ['gender', 'smoking_history']
        for col in categorical_cols:
            if df_clean[col].isnull().any():
                mode_val = df_clean[col].mode()[0]
                df_clean[col].fillna(mode_val, inplace=True)
                print(f"  Filled {col} missing values with mode: {mode_val}")
        
        # Remove duplicates
        initial_count = len(df_clean)
        df_clean = df_clean.drop_duplicates()
        duplicates_removed = initial_count - len(df_clean)
        if duplicates_removed > 0:
            print(f"  Removed {duplicates_removed} duplicate records")
        
        # Standardize categorical values
        df_clean['gender'] = df_clean['gender'].str.capitalize()
        df_clean['smoking_history'] = df_clean['smoking_history'].str.lower()
        
        print(f"✅ Cleaning complete. Records: {len(df_clean)}")
        
        return df_clean
    
    def encode_features(self, df):
        """
        Encode categorical features
        
        Returns:
            DataFrame: Encoded data
        """
        print("🔢 Encoding categorical features...")
        
        df_encoded = df.copy()
        
        # Label encode gender
        gender_encoder = LabelEncoder()
        df_encoded['gender_encoded'] = gender_encoder.fit_transform(df_encoded['gender'])
        
        # One-hot encode smoking history
        smoking_dummies = pd.get_dummies(df_encoded['smoking_history'], prefix='smoking')
        df_encoded = pd.concat([df_encoded, smoking_dummies], axis=1)
        
        print(f"  Encoded gender: {dict(enumerate(gender_encoder.classes_))}")
        print(f"  Created {len(smoking_dummies.columns)} smoking history columns")
        
        return df_encoded
    
    def normalize_features(self, df, feature_cols):
        """
        Z-score normalization (standardization)
        
        Returns:
            DataFrame: Normalized data
        """
        print("📊 Normalizing features (z-score)...")
        
        df_normalized = df.copy()
        
        scaler = StandardScaler()
        df_normalized[feature_cols] = scaler.fit_transform(df[feature_cols])
        
        # Save scaler for later use
        import joblib
        joblib.dump(scaler, os.path.join(self.output_dir, 'scaler.pkl'))
        
        print(f"  Normalized {len(feature_cols)} features")
        print(f"  Mean: {df_normalized[feature_cols].mean().mean():.4f}")
        print(f"  Std: {df_normalized[feature_cols].std().mean():.4f}")
        
        return df_normalized
    
    def create_stratified_splits(self, df, target_col='diabetes', test_size=0.2, val_size=0.1):
        """
        Create stratified train/validation/test splits
        
        Returns:
            tuple: (train_df, val_df, test_df)
        """
        print("🔀 Creating stratified splits...")
        
        # First split: train+val vs test
        train_val_df, test_df = train_test_split(
            df,
            test_size=test_size,
            stratify=df[target_col],
            random_state=42
        )
        
        # Second split: train vs val
        val_ratio = val_size / (1 - test_size)
        train_df, val_df = train_test_split(
            train_val_df,
            test_size=val_ratio,
            stratify=train_val_df[target_col],
            random_state=42
        )
        
        print(f"  Training set: {len(train_df)} ({len(train_df)/len(df)*100:.1f}%)")
        print(f"  Validation set: {len(val_df)} ({len(val_df)/len(df)*100:.1f}%)")
        print(f"  Test set: {len(test_df)} ({len(test_df)/len(df)*100:.1f}%)")
        
        # Verify stratification
        print(f"\n  Diabetes distribution:")
        print(f"    Training: {train_df[target_col].mean()*100:.1f}%")
        print(f"    Validation: {val_df[target_col].mean()*100:.1f}%")
        print(f"    Test: {test_df[target_col].mean()*100:.1f}%")
        
        return train_df, val_df, test_df
    
    def run_pipeline(self):
        """
        Execute complete ETL pipeline
        
        Returns:
            dict: Pipeline results and statistics
        """
        print("\n" + "="*60)
        print("🚀 Starting ETL Pipeline")
        print("="*60 + "\n")
        
        # Load raw data
        print("📂 Loading raw data...")
        df_raw = pd.read_csv(self.input_path)
        print(f"  Loaded {len(df_raw)} records with {len(df_raw.columns)} columns\n")
        
        # Validate schema
        df_valid, df_invalid = self.validate_schema(df_raw)
        
        # Save invalid records to quarantine
        if len(df_invalid) > 0:
            quarantine_path = os.path.join(self.quarantine_dir, 'invalid_records.csv')
            df_invalid.to_csv(quarantine_path, index=False)
            print(f"  Quarantined records saved to: {quarantine_path}\n")
        
        # Clean data
        df_clean = self.clean_data(df_valid)
        
        # Encode categorical features
        df_encoded = self.encode_features(df_clean)
        
        # Normalize numeric features
        numeric_features = ['age', 'bmi', 'HbA1c_level', 'blood_glucose_level']
        df_normalized = self.normalize_features(df_encoded, numeric_features)
        
        # Create stratified splits
        train_df, val_df, test_df = self.create_stratified_splits(df_normalized)
        
        # Save processed datasets
        print("\n💾 Saving processed datasets...")
        train_path = os.path.join(self.output_dir, 'train.csv')
        val_path = os.path.join(self.output_dir, 'validation.csv')
        test_path = os.path.join(self.output_dir, 'test.csv')
        
        train_df.to_csv(train_path, index=False)
        val_df.to_csv(val_path, index=False)
        test_df.to_csv(test_path, index=False)
        
        print(f"  Training data: {train_path}")
        print(f"  Validation data: {val_path}")
        print(f"  Test data: {test_path}")
        
        # Generate summary statistics
        summary = {
            'total_raw_records': len(df_raw),
            'valid_records': len(df_valid),
            'invalid_records': len(df_invalid),
            'final_records': len(df_clean),
            'training_records': len(train_df),
            'validation_records': len(val_df),
            'test_records': len(test_df),
            'diabetes_prevalence': float(df_clean['diabetes'].mean()),
            'features': list(df_clean.columns)
        }
        
        # Save summary
        summary_path = os.path.join(self.output_dir, 'etl_summary.json')
        with open(summary_path, 'w') as f:
            json.dump(summary, f, indent=2)
        
        print("\n" + "="*60)
        print("✅ ETL Pipeline Complete!")
        print("="*60)
        
        return summary

# Run ETL pipeline
if __name__ == '__main__':
    etl = DiabetesETL('data/raw/diabetes-prediction-dataset.zip')
    results = etl.run_pipeline()
    
    print("\n📊 Pipeline Summary:")
    for key, value in results.items():
        if key != 'features':
            print(f"  {key}: {value}")