# src/evaluation/thresholds.py
"""
Threshold Optimizer for EquiLend AI
Optimizes decision threshold using Precision-Recall curve
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import precision_recall_curve, confusion_matrix, f1_score
import warnings
warnings.filterwarnings('ignore')


class ThresholdOptimizer:
    """
    Optimize classification threshold for credit scoring
    Balances risk tolerance with business approval goals
    """
    
    def __init__(self, model, X_val, y_val):
        self.model = model
        self.X_val = X_val
        self.y_val = y_val.values if hasattr(y_val, 'values') else y_val
        self.y_proba = None
        self.precision = None
        self.recall = None
        self.thresholds = None
        
    def fit(self):
        """Compute Precision-Recall curve"""
        self.y_proba = self.model.predict_proba(self.X_val)[:, 1]
        self.precision, self.recall, self.thresholds = precision_recall_curve(
            self.y_val, self.y_proba
        )
        return self
    
    def find_optimal_threshold(self, strategy='balanced'):
        """
        Find optimal threshold based on strategy:
        - 'conservative': High precision (low risk, approve fewer)
        - 'balanced': Maximize F1 score (best trade-off)
        - 'aggressive': High recall (approve more, higher risk)
        """
        if self.precision is None:
            self.fit()
            
        if strategy == 'conservative':
            # Target 85% precision
            idx = np.argmin(np.abs(self.precision[:-1] - 0.85))
            return self.thresholds[idx]
        
        elif strategy == 'aggressive':
            # Target 85% recall
            idx = np.argmin(np.abs(self.recall[:-1] - 0.85))
            return self.thresholds[idx]
        
        else:  # balanced - maximize F1
            f1_scores = 2 * (self.precision[:-1] * self.recall[:-1]) / \
                       (self.precision[:-1] + self.recall[:-1] + 1e-10)
            best_idx = np.argmax(f1_scores)
            return self.thresholds[best_idx]
    
    def evaluate_threshold(self, threshold):
        """Evaluate model performance at specific threshold"""
        y_pred = (self.y_proba >= threshold).astype(int)
        
        tn, fp, fn, tp = confusion_matrix(self.y_val, y_pred).ravel()
        
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
        approval_rate = (tp + fp) / len(self.y_val)
        
        return {
            'threshold': threshold,
            'precision': precision,
            'recall': recall,
            'f1_score': f1,
            'approval_rate': approval_rate,
            'false_positives': fp,
            'false_negatives': fn
        }
    
    def plot_pr_curve(self, save_path=None):
        """Plot Precision-Recall curve with optimal thresholds"""
        if self.precision is None:
            self.fit()
            
        plt.figure(figsize=(12, 5))
        
        # Plot 1: PR Curve
        plt.subplot(1, 2, 1)
        plt.plot(self.recall, self.precision, 'b-', linewidth=2, label='PR Curve')
        
        # Mark different strategies
        strategies = {'Conservative': 'conservative', 'Balanced': 'balanced', 'Aggressive': 'aggressive'}
        colors = {'Conservative': 'red', 'Balanced': 'green', 'Aggressive': 'orange'}
        markers = {'Conservative': 's', 'Balanced': 'o', 'Aggressive': '^'}
        
        for name, strategy in strategies.items():
            thresh = self.find_optimal_threshold(strategy)
            idx = np.argmin(np.abs(self.thresholds - thresh))
            metrics = self.evaluate_threshold(thresh)
            plt.plot(metrics['recall'], metrics['precision'], 
                    marker=markers[name], color=colors[name], markersize=10,
                    label=f'{name}: th={thresh:.3f} (P={metrics["precision"]:.3f}, R={metrics["recall"]:.3f})')
        
        plt.xlabel('Recall')
        plt.ylabel('Precision')
        plt.title('Precision-Recall Curve')
        plt.legend(loc='best')
        plt.grid(True, alpha=0.3)
        
        # Plot 2: Metrics vs Threshold
        plt.subplot(1, 2, 2)
        thresholds_test = np.linspace(0, 1, 100)
        precisions = []
        recalls = []
        f1_scores = []
        approval_rates = []
        
        for thresh in thresholds_test:
            m = self.evaluate_threshold(thresh)
            precisions.append(m['precision'])
            recalls.append(m['recall'])
            f1_scores.append(m['f1_score'])
            approval_rates.append(m['approval_rate'])
        
        plt.plot(thresholds_test, precisions, 'b-', label='Precision', linewidth=2)
        plt.plot(thresholds_test, recalls, 'r-', label='Recall', linewidth=2)
        plt.plot(thresholds_test, f1_scores, 'g-', label='F1 Score', linewidth=2)
        plt.plot(thresholds_test, approval_rates, 'm--', label='Approval Rate', linewidth=2)
        plt.axvline(x=0.5, color='gray', linestyle=':', label='Default (0.5)')
        plt.xlabel('Threshold')
        plt.ylabel('Score')
        plt.title('Metrics vs Threshold')
        plt.legend(loc='best')
        plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"✅ Plot saved to {save_path}")
        
        plt.show()
    
    def get_recommendation(self):
        """Print business recommendations"""
        print("\n" + "="*60)
        print("📊 THRESHOLD OPTIMIZATION REPORT")
        print("="*60)
        
        results = {}
        for strategy in ['conservative', 'balanced', 'aggressive']:
            thresh = self.find_optimal_threshold(strategy)
            metrics = self.evaluate_threshold(thresh)
            results[strategy] = {'threshold': thresh, 'metrics': metrics}
        
        # Conservative
        print(f"\n🛡️ CONSERVATIVE (Low Risk):")
        print(f"   Threshold: {results['conservative']['threshold']:.3f}")
        print(f"   Precision: {results['conservative']['metrics']['precision']:.3f} ({results['conservative']['metrics']['precision']*100:.1f}% correct)")
        print(f"   Approval Rate: {results['conservative']['metrics']['approval_rate']:.1%}")
        
        # Balanced
        print(f"\n⚖️ BALANCED (Recommended):")
        print(f"   Threshold: {results['balanced']['threshold']:.3f}")
        print(f"   Precision: {results['balanced']['metrics']['precision']:.3f}")
        print(f"   Recall: {results['balanced']['metrics']['recall']:.3f}")
        print(f"   F1 Score: {results['balanced']['metrics']['f1_score']:.3f}")
        print(f"   Approval Rate: {results['balanced']['metrics']['approval_rate']:.1%}")
        
        # Aggressive
        print(f"\n🚀 AGGRESSIVE (High Growth):")
        print(f"   Threshold: {results['aggressive']['threshold']:.3f}")
        print(f"   Recall: {results['aggressive']['metrics']['recall']:.3f} ({results['aggressive']['metrics']['recall']*100:.1f}% captured)")
        print(f"   Approval Rate: {results['aggressive']['metrics']['approval_rate']:.1%}")
        
        # Compare with default
        default = self.evaluate_threshold(0.5)
        print(f"\n📈 IMPROVEMENT vs DEFAULT (0.5):")
        print(f"   Default F1: {default['f1_score']:.3f}")
        print(f"   Balanced F1: {results['balanced']['metrics']['f1_score']:.3f}")
        print(f"   Improvement: +{(results['balanced']['metrics']['f1_score'] - default['f1_score'])*100:.1f}%")
        
        print("\n" + "="*60)
        return results


# ============================================
# TEST FUNCTION
# ============================================

def test_threshold_optimizer():
    """Test the threshold optimizer with sample data"""
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.model_selection import train_test_split
    
    print("="*60)
    print("TESTING THRESHOLD OPTIMIZER")
    print("="*60)
    
    # Load data
    data = pd.read_csv("data/equilend_mock_data.csv")
    X = data.drop("default_status", axis=1)
    y = data["default_status"]
    
    # Preprocess
    X = pd.get_dummies(X, drop_first=True)
    X = X.fillna(X.mean())
    
    # Split
    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.3, random_state=42)
    
    # Train model
    model = RandomForestClassifier(n_estimators=100, class_weight="balanced", random_state=42)
    model.fit(X_train, y_train)
    print("✅ Model trained")
    
    # Optimize threshold
    optimizer = ThresholdOptimizer(model, X_val, y_val)
    optimizer.fit()
    
    # Plot PR curve
    optimizer.plot_pr_curve(save_path="data/pr_curve.png")
    
    # Get recommendations
    results = optimizer.get_recommendation()
    
    print("\n✅ Test complete! Check 'data/pr_curve.png'")
    return optimizer


if __name__ == "__main__":
    test_threshold_optimizer()