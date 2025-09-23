import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder

class MLPreprocessor:
    def __init__(self):
        self.scaler = StandardScaler()
        self.label_encoders = {}

    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        # Always work on a copy to avoid modifying original
        df = df.copy()

        # Detect column types
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        categorical_cols = df.select_dtypes(exclude=[np.number]).columns.tolist()

        # Handle missing values
        for col in numeric_cols:
            df[col] = df[col].fillna(df[col].mean())
        for col in categorical_cols:
            df[col] = df[col].fillna(df[col].mode()[0])

        # Encode categorical variables
        for col in categorical_cols:
            le = LabelEncoder()
            df[col] = le.fit_transform(df[col].astype(str))
            self.label_encoders[col] = le

        # Scale numeric features safely
        if numeric_cols:
            df[numeric_cols] = df[numeric_cols].astype(float)  # ensure float dtype
            df[numeric_cols] = self.scaler.fit_transform(df[numeric_cols])

        return df
