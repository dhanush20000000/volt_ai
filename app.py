from flask import Flask, render_template, request, jsonify
import pandas as pd
import numpy as np
import joblib
from datetime import datetime
import os
import json
from ml.engine import EnergyMLEngine

app = Flask(__name__)
engine = EnergyMLEngine()

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/api/stats')
def get_stats():
    df = pd.read_csv('data/energy_usage.csv')
    df['timestamp'] = pd.to_datetime(df['timestamp'])
    
    daily_series = df.groupby(df['timestamp'].dt.date)['total_energy'].sum().tail(30)
    daily_list = daily_series.tolist()
    daily_labels = [str(d) for d in daily_series.index]
    
    hourly_series = df.groupby(df['timestamp'].dt.hour)['total_energy'].mean()
    hourly_list = hourly_series.tolist()
    
    return jsonify({
        'daily_usage': dict(zip(daily_labels, daily_list)),
        'hourly_avg': hourly_list,
        'summary': {
            'total_30d': round(sum(daily_list), 2),
            'avg_daily': round(np.mean(daily_list), 2),
            'peak_hour': int(np.argmax(hourly_list))
        }
    })

@app.route('/api/comparison')
def get_comparison():
    return jsonify(joblib.load('ml/models/comparison_metrics.joblib'))

@app.route('/api/history')
def get_history():
    if os.path.exists('data/prediction_history.json'):
        with open('data/prediction_history.json', 'r') as f:
            return jsonify(json.load(f))
    return jsonify([])

@app.route('/api/predict', methods=['POST'])
def predict():
    data = request.json
    features = {
        'hour': int(data.get('hour', 12)),
        'day_of_week': datetime.now().weekday(),
        'month': datetime.now().month,
        'is_weekend': 1 if datetime.now().weekday() >= 5 else 0,
        'temperature': float(data.get('temperature', 25.0)),
        'voltage': 230.0,
        'prev_hour_energy': 1.5
    }
    
    prediction = engine.predict_consumption(features)
    
    # Classification for "Usage Level" and Confidence
    le = joblib.load('ml/models/label_encoder.joblib')
    clf = joblib.load('ml/models/xgboost_clf.joblib')
    cols = ['hour', 'day_of_week', 'month', 'is_weekend', 'temperature', 'voltage', 'prev_hour_energy']
    X_df = pd.DataFrame([features])[cols]
    usage_idx = clf.predict(X_df)[0]
    usage_level = le.inverse_transform([usage_idx])[0]
    confidence = round(float(np.max(clf.predict_proba(X_df))) * 100, 2)
    
    recs = engine.get_recommendations(prediction, features['hour'], features['temperature'])
    explainability = engine.get_explainability(features)
    
    result = {
        'prediction': round(prediction, 3),
        'usage_level': usage_level,
        'confidence': confidence,
        'recommendations': recs,
        'explainability': explainability,
        'model': 'xgboost'
    }
    
    engine.save_history(result)
    return jsonify(result)

if __name__ == '__main__':
    app.run(debug=True, port=5001)
