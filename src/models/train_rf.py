# src/models/train_rf.py
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, roc_auc_score, precision_score, recall_score
from sklearn.ensemble import RandomForestClassifier
from imblearn.over_sampling import SMOTE
import warnings
warnings.filterwarnings('ignore')


def train_rf_final(X_train, y_train):
    """Train final Random Forest model with SMOTE"""
    print("Applying SMOTE...")
    smote = SMOTE(random_state=42)
    X_resampled, y_resampled = smote.fit_resample(X_train, y_train)

    model = RandomForestClassifier(
        n_estimators=600,         
        max_depth=22,              
        min_samples_leaf=1,        
        min_samples_split=5,       
        max_features='sqrt',
        bootstrap=True,
        random_state=42,
        n_jobs=-1                  
    )

    print("Training Random Forest...")
    model.fit(X_resampled, y_resampled)
    return model


# ============================================
# FUNCTIONS NEEDED BY app.py
# ============================================

def train_baseline_model(X_train, y_train):
    """
    Train baseline Random Forest model (used by Streamlit app)
    """
    model = RandomForestClassifier(
        n_estimators=200,
        max_depth=10,
        class_weight="balanced",
        random_state=42
    )
    model.fit(X_train, y_train)
    return model


def evaluate_model(model, X_test, y_test):
    """
    Evaluate model and return accuracy, precision, recall
    """
    y_pred = model.predict(X_test)
    
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, zero_division=0)
    recall = recall_score(y_test, y_pred, zero_division=0)
    
    return accuracy, precision, recall


def evaluate_advanced_model(model, X_test, y_test):
    """
    Advanced evaluation with more metrics
    """
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]
    
    return {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred, zero_division=0),
        "recall": recall_score(y_test, y_pred, zero_division=0),
        "auc": roc_auc_score(y_test, y_proba)
    }


# ============================================
# MAIN - for testing
# ============================================

if __name__ == "__main__":
    df = pd.read_csv("data/equilend_mock_data.csv")
    
    # Feature Engineering
    df["bill_income_ratio"] = df["utility_bill_average"] / df["monthly_income"]
    df["risk_proxy"] = (df["utility_bill_average"] / df["monthly_income"]) - (df["repayment_history_pct"] / 100)
    df["income_to_bill_ratio"] = df["monthly_income"] / df["utility_bill_average"]
    df["repayment_bill_interaction"] = df["repayment_history_pct"] * df["utility_bill_average"]
    df["log_income"] = np.log1p(df["monthly_income"])
    
    df.replace([float("inf"), -float("inf")], pd.NA, inplace=True)
    df = pd.get_dummies(df, drop_first=True)

    X = df.drop("default_status", axis=1)
    y = df["default_status"]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    medians = X_train.median(numeric_only=True)
    X_train, X_test = X_train.fillna(medians), X_test.fillna(medians)

    model = train_rf_final(X_train, y_train)
    print(f"Accuracy: {accuracy_score(y_test, model.predict(X_test)):.4f}")
    
    # Test baseline functions
    baseline = train_baseline_model(X_train, y_train)
    acc, prec, rec = evaluate_model(baseline, X_test, y_test)
    print(f"\nBaseline Model - Acc: {acc:.4f}, Prec: {prec:.4f}, Rec: {rec:.4f}")