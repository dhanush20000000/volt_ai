import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.cluster import KMeans
from sklearn.neighbors import KNeighborsRegressor, KNeighborsClassifier
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.tree import DecisionTreeRegressor, DecisionTreeClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import joblib
import os
import json
from datetime import datetime
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from sklearn.tree import plot_tree

class EnergyMLEngine:
    def __init__(self, data_path='data/energy_usage.csv'):
        self.data_path = data_path
        self.model_dir = 'ml/models'
        self.history_file = 'data/prediction_history.json'
        if not os.path.exists(self.model_dir): os.makedirs(self.model_dir)

    def load_and_preprocess(self):
        df = pd.read_csv(self.data_path)
        df['timestamp'] = pd.to_datetime(df['timestamp'])
        df['hour'] = df['timestamp'].dt.hour
        df['day_of_week'] = df['timestamp'].dt.dayofweek
        df['month'] = df['timestamp'].dt.month
        df['is_weekend'] = df['day_of_week'].apply(lambda x: 1 if x >= 5 else 0)
        df['prev_hour_energy'] = df['total_energy'].shift(1).fillna(method='bfill')
        
        q1, q2 = df['total_energy'].quantile([0.33, 0.66])
        df['usage_level'] = df['total_energy'].apply(lambda x: 'Low' if x < q1 else ('Medium' if x < q2 else 'High'))
        return df

    def train_all(self):
        df = self.load_and_preprocess()
        features = ['hour', 'day_of_week', 'month', 'is_weekend', 'temperature', 'voltage', 'prev_hour_energy']
        X = df[features]
        
        # Regression
        y_reg = df['total_energy']
        reg = xgb.XGBRegressor(n_estimators=100, learning_rate=0.1, max_depth=5)
        reg.fit(X, y_reg)
        joblib.dump(reg, f"{self.model_dir}/regressor.joblib")
        
        # Classification
        le = LabelEncoder()
        y_clf = le.fit_transform(df['usage_level'])
        joblib.dump(le, f"{self.model_dir}/label_encoder.joblib")
        
        models = {
            'xgboost': xgb.XGBClassifier(n_estimators=100, eval_metric='mlogloss'),
            'random_forest': RandomForestClassifier(n_estimators=100),
            'decision_tree': DecisionTreeClassifier(),
            'knn': KNeighborsClassifier(),
            'naive_bayes': GaussianNB()
        }
        
        metrics = []
        for name, model in models.items():
            model.fit(X, y_clf)
            preds = model.predict(X)
            metrics.append({
                'model': name,
                'accuracy': round(accuracy_score(y_clf, preds) * 100, 2),
                'precision': round(precision_score(y_clf, preds, average='weighted') * 100, 2),
                'recall': round(recall_score(y_clf, preds, average='weighted') * 100, 2),
                'f1': round(f1_score(y_clf, preds, average='weighted') * 100, 2)
            })
            joblib.dump(model, f"{self.model_dir}/{name}_clf.joblib")
        
        joblib.dump(metrics, f"{self.model_dir}/comparison_metrics.joblib")
        
        # Ensure static image directory exists
        img_dir = 'static/img'
        if not os.path.exists(img_dir): os.makedirs(img_dir)
        
        # 1. Heatmap of Metrics
        metrics_df = pd.DataFrame(metrics).set_index('model')
        plt.figure(figsize=(10, 6))
        sns.heatmap(metrics_df, annot=True, cmap='Blues', fmt='.2f')
        plt.title('Model Performance Metrics Heatmap')
        plt.tight_layout()
        plt.savefig(f"{img_dir}/metrics_heatmap.png", transparent=True)
        plt.close()
        
        # 2. Confusion Matrix (for the best model or XGBoost)
        xgb_model = models['xgboost']
        preds_xgb = xgb_model.predict(X)
        cm = confusion_matrix(y_clf, preds_xgb)
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=le.classes_, yticklabels=le.classes_)
        plt.title('Confusion Matrix (XGBoost)')
        plt.xlabel('Predicted')
        plt.ylabel('Actual')
        plt.tight_layout()
        plt.savefig(f"{img_dir}/confusion_matrix.png", transparent=True)
        plt.close()
        
        # 3. Feature Importance Plot (using RF)
        rf = models['random_forest']
        importance = dict(zip(features, rf.feature_importances_))
        joblib.dump(importance, f"{self.model_dir}/feature_importance.joblib")
        
        plt.figure(figsize=(10, 6))
        sns.barplot(x=list(importance.values()), y=list(importance.keys()), palette='viridis')
        plt.title('Feature Importance (Random Forest)')
        plt.tight_layout()
        plt.savefig(f"{img_dir}/feature_importance.png", transparent=True)
        plt.close()
        
        # 4. Decision Tree Diagram
        dt_model = models['decision_tree']
        plt.figure(figsize=(24, 12))
        plot_tree(dt_model, feature_names=features, class_names=le.classes_.astype(str).tolist(), filled=True, max_depth=3, fontsize=10)
        plt.title('Decision Tree Diagram (Depth 3)')
        plt.tight_layout()
        plt.savefig(f"{img_dir}/decision_tree.png", transparent=True)
        plt.close()
        
        return metrics

    def get_explainability(self, input_features):
        df = pd.read_csv(self.data_path)
        importance = joblib.load(f"{self.model_dir}/feature_importance.joblib")
        contributions = []
        for feat, imp in importance.items():
            impact = "neutral"
            if feat in input_features:
                val = input_features[feat]
                if feat == 'temperature' and val > 28: impact = "increases load"
                elif feat == 'hour' and 18 <= val <= 22: impact = "increases load"
                elif feat == 'hour' and 0 <= val <= 6: impact = "decreases load"
                
            contributions.append({
                'feature': feat,
                'importance': round(imp * 100, 2),
                'impact': impact,
                'value': input_features.get(feat, "N/A")
            })
        return contributions

    def predict_consumption(self, input_features):
        model = joblib.load(f"{self.model_dir}/regressor.joblib")
        cols = ['hour', 'day_of_week', 'month', 'is_weekend', 'temperature', 'voltage', 'prev_hour_energy']
        X = pd.DataFrame([input_features])[cols]
        return float(model.predict(X)[0])

    def get_recommendations(self, predicted_usage, hour, temperature):
        recs = []
        if 18 <= hour <= 22: recs.append("Peak hours detected (6-10 PM). Reducing usage can save ~₹120/month.")
        if temperature > 28: recs.append("High heat detected. Setting AC to 24°C optimizes cost by ~25%.")
        if predicted_usage > 3.0: recs.append("High usage predicted. Check for phantom loads.")
        return recs

    def save_history(self, prediction_data):
        history = []
        if os.path.exists(self.history_file):
            with open(self.history_file, 'r') as f:
                history = json.load(f)
        
        prediction_data['time'] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        history.insert(0, prediction_data) # Newest first
        with open(self.history_file, 'w') as f:
            json.dump(history[:100], f) # Keep last 100

if __name__ == "__main__":
    engine = EnergyMLEngine()
    engine.train_all()
