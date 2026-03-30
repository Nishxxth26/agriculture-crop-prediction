import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import LabelEncoder
import pickle
import warnings
warnings.filterwarnings('ignore')

print("Starting training process...")

# 1. Load data
try:
    df = pd.read_csv('datafile (1).csv')
    print("Data loaded correctly, rows:", len(df))
except Exception as e:
    print("Error loading data:", e)
    exit()

# 2. Clean column names
df.columns = [col.strip() for col in df.columns]

# 3. Features and target
X = df[['Crop', 'State']]
y = df['Yield (Quintal/ Hectare)']

# 4. Encode categorical features
crop_encoder = LabelEncoder()
state_encoder = LabelEncoder()

# We use .copy() to avoid SettingWithCopyWarning, just in case
X_encoded = X.copy()
X_encoded['Crop'] = crop_encoder.fit_transform(X['Crop'])
X_encoded['State'] = state_encoder.fit_transform(X['State'])

# 5. Train the Random Forest Model
# This is a solid, standard ML model, heavily used for regression tasks
print("Training the Random Forest model...")
model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X_encoded, y)

# 6. Save the model and encoders using pickle
with open('model.pkl', 'wb') as f:
    pickle.dump(model, f)
with open('crop_encoder.pkl', 'wb') as f:
    pickle.dump(crop_encoder, f)
with open('state_encoder.pkl', 'wb') as f:
    pickle.dump(state_encoder, f)

print("✅ Model trained and saved successfully (model.pkl)")
