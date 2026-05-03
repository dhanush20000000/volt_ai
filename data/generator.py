import pandas as pd
import numpy as np
from datetime import datetime, timedelta

def generate_energy_data(num_days=365):
    start_date = datetime(2023, 1, 1)
    data = []
    
    for day in range(num_days):
        current_day = start_date + timedelta(days=day)
        is_weekend = current_day.weekday() >= 5
        
        for hour in range(24):
            timestamp = current_day + timedelta(hours=hour)
            
            # Temperature: base 20C + seasonal variation + daily variation
            seasonal_temp = 10 * np.sin(2 * np.pi * day / 365)
            daily_temp = 5 * np.sin(2 * np.pi * (hour - 6) / 24)
            temp = 20 + seasonal_temp + daily_temp + np.random.normal(0, 1)
            
            # Occupancy probability: higher in morning and evening
            if 8 <= hour <= 18:
                occ_prob = 0.2 if not is_weekend else 0.8
            else:
                occ_prob = 0.9
            
            is_occupied = np.random.random() < occ_prob
            
            # Base Load (fridge, standby)
            base_load = 0.2 + np.random.normal(0, 0.05)
            
            # AC Usage: depends on temperature and occupancy
            ac_usage = 0
            if temp > 25 and is_occupied:
                ac_usage = (temp - 25) * 0.5 + np.random.normal(0, 0.2)
            
            # Lighting: depends on hour and occupancy
            lighting = 0
            if (hour < 7 or hour > 18) and is_occupied:
                lighting = 0.3 + np.random.normal(0, 0.05)
            
            # Kitchen/Appliances: peak during meal times
            appliances = 0
            if is_occupied:
                if 7 <= hour <= 9 or 12 <= hour <= 13 or 19 <= hour <= 21:
                    appliances = 1.5 + np.random.normal(0, 0.3)
                else:
                    appliances = 0.5 + np.random.normal(0, 0.1)
            
            total_energy = base_load + ac_usage + lighting + appliances
            total_energy = max(0.1, total_energy) # Ensure non-negative
            
            voltage = 230 + np.random.normal(0, 2)
            current = (total_energy * 1000) / voltage # approximate
            
            data.append({
                'timestamp': timestamp,
                'temperature': round(temp, 2),
                'voltage': round(voltage, 2),
                'current': round(current, 2),
                'appliance_ac': round(max(0, ac_usage), 2),
                'appliance_lighting': round(max(0, lighting), 2),
                'appliance_others': round(max(0, appliances), 2),
                'total_energy': round(total_energy, 2)
            })
            
    df = pd.DataFrame(data)
    df.to_csv('data/energy_usage.csv', index=False)
    print(f"Generated {len(df)} rows of data and saved to data/energy_usage.csv")

if __name__ == "__main__":
    generate_energy_data()
