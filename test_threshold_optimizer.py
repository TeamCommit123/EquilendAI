# test_threshold_optimizer.py
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from src.evaluation.thresholds import ThresholdOptimizer

def main():
    print("="*60)
    print("🎯 EQUILEND AI - THRESHOLD OPTIMIZER TEST")
    print("="*60)
    
    # 1. Load data
    print("\n📂 Loading data...")
    data = pd.read_csv("data/equilend_mock_data.csv")
    print(f"   Loaded {len(data)} samples")
    
    # 2. Prepare features
    X = data.drop("default_status", axis=1)
    y = data["default_status"]
    
    # 3. Preprocess (one-hot encode categorical variables)
    X = pd.get_dummies(X, drop_first=True)
    X = X.fillna(X.mean())
    print(f"   Features: {X.shape[1]}")
    
    # 4. Split data
    X_temp, X_test, y_temp, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    X_train, X_val, y_train, y_val = train_test_split(X_temp, y_temp, test_size=0.25, random_state=42)
    print(f"\n📊 Data split: Train={len(X_train)}, Val={len(X_val)}, Test={len(X_test)}")
    
    # 5. Train model
    print("\n🤖 Training Random Forest model...")
    model = RandomForestClassifier(
        n_estimators=200,
        max_depth=10,
        class_weight="balanced",
        random_state=42
    )
    model.fit(X_train, y_train)
    print("   Model trained successfully!")
    
    # 6. Initialize and run threshold optimizer
    print("\n🎯 Optimizing decision threshold...")
    optimizer = ThresholdOptimizer(model, X_val, y_val)
    optimizer.fit()
    
    # 7. Get recommendations
    results = optimizer.get_recommendation()
    
    # 8. Plot PR curve
    print("\n📊 Generating Precision-Recall curve...")
    optimizer.plot_pr_curve(save_path="data/threshold_optimization_plot.png")
    
    # 9. Test on validation set with optimized threshold
    print("\n🔍 Testing with optimized threshold...")
    best_threshold = results['balanced']
    y_pred_optimized = (optimizer.y_proba >= best_threshold).astype(int)
    
    # Calculate improvement
    from sklearn.metrics import f1_score
    default_f1 = f1_score(y_val, (optimizer.y_proba >= 0.5).astype(int))
    optimized_f1 = f1_score(y_val, y_pred_optimized)
    
    print(f"\n📈 IMPROVEMENT SUMMARY:")
    print(f"   Default (0.5) F1 Score: {default_f1:.4f}")
    print(f"   Optimized ({best_threshold:.3f}) F1 Score: {optimized_f1:.4f}")
    print(f"   Improvement: +{(optimized_f1 - default_f1)*100:.2f}%")
    
    print("\n✅ Threshold optimization complete!")
    print("   Check 'data/threshold_optimization_plot.png' for visualization")

if __name__ == "__main__":
    main()