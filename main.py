# from fastapi import FastAPI, HTTPException
# from fastapi.middleware.cors import CORSMiddleware  # <-- Add this
# from pydantic import BaseModel
# import joblib
# import numpy as np
# import uvicorn
# from sklearn.metrics.pairwise import haversine_distances
# import pandas as pd

# app = FastAPI(title="Vehicle Risk Prediction API")

# # ----------------------------
# # Add CORS middleware here
# # ----------------------------
# origins = ["*"]  # Allow all origins; change to specific URLs in production
# app.add_middleware(
#     CORSMiddleware,
#     allow_origins=origins,
#     allow_credentials=True,
#     allow_methods=["*"],  # GET, POST, OPTIONS, etc.
#     allow_headers=["*"],
# )

# # Load the pre-trained model and accidents data
# try:
#     model = joblib.load('risk_model_cpu.pkl')
#     accidents_df = joblib.load('accidents_data.pkl')
#     print(f"Loaded {len(accidents_df)} accident records")
# except FileNotFoundError:
#     raise HTTPException(status_code=500, detail="Model or data not found. Run train_model.py first.")

# class PredictionInput(BaseModel):
#     temperature: float  # in °C
#     humidity: float     # in %
#     altitude: float     # Not used, but kept
#     latitude: float
#     longitude: float


# class StatsInput(BaseModel):
#     history: list[dict]  # List of historical data points

# @app.post("/predict")
# def predict_risk(input_data: PredictionInput):
#     # Prepare features: temp, hum, lat, lng (no normalization needed for RF)
#     features = np.array([[input_data.temperature, input_data.humidity, input_data.latitude, input_data.longitude]])
#     risk_prob = model.predict_proba(features)[0][1]  # Probability of high risk
    
#     risk_level = "HIGH" if risk_prob > 0.5 else "LOW"
#     return {
#         "risk_probability": float(risk_prob),
#         "risk_level": risk_level,
#         "recommendation": "Avoid travel or proceed with caution" if risk_level == "HIGH" else "Safe conditions"
#     }

# @app.post("/stats")
# def compute_stats(input_data: StatsInput):
#     if not input_data.history:
#         raise HTTPException(status_code=400, detail="History required")
    
#     # Environmental stats from history
#     temps = [entry.get('temperature', 0) for entry in input_data.history]
#     hums = [entry.get('humidity', 0) for entry in input_data.history]
    
#     avg_temp = np.mean(temps)
#     avg_hum = np.mean(hums)
#     env_incidents = sum(1 for t, h in zip(temps, hums) if t > 40 or h > 70)
    
#     # Real incidents from dataset: For each history point, count nearby accidents (within 0.01 deg ~1km)
#     total_incidents = 0
#     risk_zones = []
#     for entry in input_data.history:
#         lat, lon = entry.get('latitude', 0), entry.get('longitude', 0)
#         if lat and lon:
#             # Haversine distance (in km, but we use deg for approx)
#             dist_matrix = haversine_distances(
#                 np.array([[lat, lon]]), 
#                 accidents_df[['Start_Lat', 'Start_Lng']].values
#             ) * 111  # Approx km
#             nearby = accidents_df[dist_matrix[0] < 1]  # Within 1km
#             nearby_incidents = len(nearby[nearby['Severity'] >= 3])
#             total_incidents += nearby_incidents
#             if nearby_incidents > 0:
#                 risk_zones.append({
#                     "lat": lat,
#                     "lon": lon,
#                     "nearby_high_severity": nearby_incidents
#                 })
    
#     return {
#         "average_temperature": float(avg_temp),
#         "average_humidity": float(avg_hum),
#         "environmental_incidents": env_incidents,
#         "total_historical_incidents_near_zones": int(total_incidents),
#         "risk_zones": risk_zones[:5]  # Top 5 risky zones from history
#     }

# if __name__ == "__main__":
#     uvicorn.run(app, host="0.0.0.0", port=8000)
# from fastapi import FastAPI, HTTPException
# from fastapi.middleware.cors import CORSMiddleware
# from pydantic import BaseModel
# import numpy as np
# import pandas as pd
# from sklearn.ensemble import RandomForestClassifier
# from sklearn.model_selection import train_test_split
# from sklearn.preprocessing import StandardScaler
# import joblib
# import logging
# from datetime import datetime
# import json

# # Configure logging
# logging.basicConfig(level=logging.INFO)
# logger = logging.getLogger(__name__)

# app = FastAPI(title="Vehicle Risk Prediction API")

# # CORS middleware to allow frontend requests
# app.add_middleware(
#     CORSMiddleware,
#     allow_origins=["http://localhost:3000", "http://127.0.0.1:3000", "*"],
#     allow_methods=["*"],
#     allow_headers=["*"],
# )

# # ML Model and preprocessing
# model = None
# scaler = StandardScaler()
# is_trained = False
# feature_columns = ['temperature', 'humidity', 'latitude', 'longitude', 'altitude', 'hour']

# class TrainingData(BaseModel):
#     temperature: float
#     humidity: float
#     latitude: float
#     longitude: float
#     altitude: float = 0
#     timestamp: str
#     label: list = None  # [high, medium, low] one-hot encoded

# class PredictionData(BaseModel):
#     temperature: float
#     humidity: float
#     latitude: float
#     longitude: float
#     altitude: float = 0
#     timestamp: str

# class TrainingRequest(BaseModel):
#     data: list[TrainingData]

# class PredictionRequest(BaseModel):
#     data: PredictionData

# @app.on_event("startup")
# async def startup_event():
#     """Initialize model on startup"""
#     global model
#     model = RandomForestClassifier(
#         n_estimators=100,
#         max_depth=10,
#         random_state=42
#     )
#     logger.info("ML Model initialized")

# @app.get("/")
# async def root():
#     return {"message": "Vehicle Risk Prediction API", "status": "running"}

# @app.get("/status")
# async def get_status():
#     return {
#         "is_trained": is_trained,
#         "model_type": "RandomForest",
#         "feature_columns": feature_columns
#     }

# @app.post("/train")
# async def train_model(request: TrainingRequest):
#     global model, scaler, is_trained
    
#     try:
#         if len(request.data) < 10:
#             raise HTTPException(status_code=400, detail="Insufficient training data (min 10 samples required)")
        
#         # Convert to DataFrame
#         df = pd.DataFrame([item.dict() for item in request.data])
        
#         # Extract hour from timestamp
#         df['hour'] = pd.to_datetime(df['timestamp']).dt.hour
        
#         # Prepare features and labels
#         X = df[feature_columns]
        
#         # Convert one-hot labels to single class labels
#         y = np.argmax(np.array([item.label for item in request.data]), axis=1)
        
#         # Split data
#         X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        
#         # Scale features
#         X_train_scaled = scaler.fit_transform(X_train)
#         X_test_scaled = scaler.transform(X_test)
        
#         # Train model
#         model.fit(X_train_scaled, y_train)
        
#         # Calculate accuracy
#         train_accuracy = model.score(X_train_scaled, y_train)
#         test_accuracy = model.score(X_test_scaled, y_test)
        
#         is_trained = True
        
#         logger.info(f"Model trained successfully. Train accuracy: {train_accuracy:.3f}, Test accuracy: {test_accuracy:.3f}")
        
#         return {
#             "status": "success",
#             "train_accuracy": round(train_accuracy, 3),
#             "test_accuracy": round(test_accuracy, 3),
#             "training_samples": len(X_train),
#             "test_samples": len(X_test)
#         }
        
#     except Exception as e:
#         logger.error(f"Training error: {str(e)}")
#         raise HTTPException(status_code=500, detail=f"Training failed: {str(e)}")

# @app.post("/predict")
# async def predict_risk(request: PredictionRequest):
#     global model, scaler, is_trained
    
#     if not is_trained:
#         raise HTTPException(status_code=400, detail="Model not trained yet")
    
#     try:
#         # Prepare features
#         data_dict = request.data.dict()
#         hour = datetime.fromisoformat(data_dict['timestamp'].replace('Z', '+00:00')).hour
#         data_dict['hour'] = hour
        
#         features = np.array([[data_dict[col] for col in feature_columns]])
        
#         # Scale features
#         features_scaled = scaler.transform(features)
        
#         # Make prediction
#         prediction_proba = model.predict_proba(features_scaled)[0]
#         prediction_class = model.predict(features_scaled)[0]
        
#         risk_levels = ['Faible', 'Moyen', 'Élevé']
        
#         # Analyze feature importance for explanation
#         feature_importance = dict(zip(feature_columns, model.feature_importances_))
        
#         # Generate risk factors explanation
#         factors = generate_risk_factors(data_dict, prediction_proba, feature_importance)
        
#         return {
#             "level": risk_levels[prediction_class],
#             "confidence": float(prediction_proba[prediction_class]),
#             "probabilities": {
#                 "Faible": float(prediction_proba[0]),
#                 "Moyen": float(prediction_proba[1]),
#                 "Élevé": float(prediction_proba[2])
#             },
#             "factors": factors,
#             "source": "ML Model"
#         }
        
#     except Exception as e:
#         logger.error(f"Prediction error: {str(e)}")
#         raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")

# def generate_risk_factors(data, probabilities, importance):
#     factors = []
    
#     # Temperature factor
#     if data['temperature'] > 40:
#         factors.append(f"🌡️ Température élevée ({data['temperature']}°C)")
#     elif data['temperature'] < 0:
#         factors.append(f"🌡️ Température basse ({data['temperature']}°C)")
    
#     # Humidity factor
#     if data['humidity'] > 80:
#         factors.append(f"💧 Humidité élevée ({data['humidity']}%)")
    
#     # Time factor
#     hour = data['hour']
#     if hour >= 20 or hour <= 6:
#         factors.append(f"🌙 Conduite nocturne ({hour}h)")
    
#     # Location factors (example - you can customize based on your zones)
#     if 36.8 <= data['latitude'] <= 36.81 and 10.18 <= data['longitude'] <= 10.19:
#         factors.append("📍 Zone urbaine dense")
    
#     # Model confidence
#     max_prob = max(probabilities)
#     if max_prob > 0.8:
#         factors.append("🤖 Forte confiance du modèle")
#     elif max_prob < 0.6:
#         factors.append("🤖 Faible confiance du modèle")
    
#     return factors if factors else ["✅ Conditions optimales"]

# @app.post("/save_model")
# async def save_model():
#     if not is_trained:
#         raise HTTPException(status_code=400, detail="No trained model to save")
    
#     try:
#         joblib.dump(model, 'vehicle_risk_model.joblib')
#         joblib.dump(scaler, 'scaler.joblib')
#         return {"status": "success", "message": "Model saved successfully"}
#     except Exception as e:
#         raise HTTPException(status_code=500, detail=f"Failed to save model: {str(e)}")

# @app.post("/load_model")
# async def load_model():
#     global model, scaler, is_trained
#     try:
#         model = joblib.load('vehicle_risk_model.joblib')
#         scaler = joblib.load('scaler.joblib')
#         is_trained = True
#         return {"status": "success", "message": "Model loaded successfully"}
#     except Exception as e:
#         raise HTTPException(status_code=500, detail=f"Failed to load model: {str(e)}")

# if __name__ == "__main__":
#     import uvicorn
#     uvicorn.run(app, host="0.0.0.0", port=8000)
###########first working code 
# from fastapi import FastAPI, HTTPException
# from fastapi.middleware.cors import CORSMiddleware
# from pydantic import BaseModel
# import numpy as np
# import pandas as pd
# from sklearn.ensemble import RandomForestClassifier
# from sklearn.model_selection import train_test_split
# from sklearn.preprocessing import StandardScaler
# import joblib
# import logging
# from datetime import datetime

# # Configure logging
# logging.basicConfig(level=logging.INFO)
# logger = logging.getLogger(__name__)

# app = FastAPI(title="Vehicle Risk Prediction API")

# # CORS - allow any origin for dev (adjust for production)
# app.add_middleware(
#     CORSMiddleware,
#     allow_origins=["*"],
#     allow_methods=["*"],
#     allow_headers=["*"],
# )

# # Globals
# model = None
# scaler = StandardScaler()
# is_trained = False
# feature_columns = ['temperature', 'humidity', 'latitude', 'longitude', 'altitude', 'hour']

# # ---------- Pydantic models ----------
# class TrainingData(BaseModel):
#     temperature: float
#     humidity: float
#     latitude: float
#     longitude: float
#     altitude: float = 0
#     timestamp: str
#     label: list = None  # optional one-hot [high,medium,low]

# class PredictionData(BaseModel):
#     temperature: float
#     humidity: float
#     latitude: float
#     longitude: float
#     altitude: float = 0
#     timestamp: str

# class TrainingRequest(BaseModel):
#     data: list[TrainingData]

# class PredictionRequest(BaseModel):
#     data: PredictionData

# # ---------- helper for pydantic compatibility ----------
# def to_dict(item):
#     """Support Pydantic v2 (.model_dump) and v1 (.dict)."""
#     if hasattr(item, "model_dump"):
#         return item.model_dump()
#     if hasattr(item, "dict"):
#         return item.dict()
#     # fallback (should not happen)
#     return dict(item)

# # ---------- startup ----------
# @app.on_event("startup")
# async def startup_event():
#     global model
#     model = RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42)
#     logger.info("ML Model initialized")

# @app.get("/")
# async def root():
#     return {"message": "Vehicle Risk Prediction API", "status": "running"}

# @app.get("/status")
# async def get_status():
#     return {
#         "is_trained": is_trained,
#         "model_type": "RandomForest",
#         "feature_columns": feature_columns
#     }

# # ---------- training ----------
# @app.post("/train")
# async def train_model(request: TrainingRequest):
#     global model, scaler, is_trained

#     try:
#         if len(request.data) < 10:
#             raise HTTPException(status_code=400, detail="Insufficient training data (min 10 samples required)")

#         # Convert to DataFrame safely
#         rows = [to_dict(item) for item in request.data]
#         df = pd.DataFrame(rows)

#         # ensure timestamp and hour
#         df['timestamp'] = pd.to_datetime(df['timestamp'], errors='coerce').fillna(pd.Timestamp.now())
#         df['hour'] = df['timestamp'].dt.hour

#         # Prepare X
#         for col in feature_columns:
#             if col not in df.columns:
#                 df[col] = 0
#         X = df[feature_columns].astype(float).values

#         # Build y robustly: allow missing or malformed one-hot labels
#         labels = []
#         for item in rows:
#             lab = None
#             if item.get('label') is not None:
#                 try:
#                     # if label is one-hot list -> argmax
#                     lab = int(np.argmax(np.array(item['label'])))
#                 except Exception:
#                     lab = None
#             if lab is None:
#                 # fallback labeling heuristic (same as your frontend fallback)
#                 t = float(item.get('temperature', 0))
#                 h = float(item.get('humidity', 0))
#                 if t > 60 or h > 80:
#                     lab = 2  # Élevé
#                 elif t > 40 or h > 70:
#                     lab = 1  # Moyen
#                 else:
#                     lab = 0  # Faible
#             labels.append(lab)
#         y = np.array(labels, dtype=int)

#         # Train-test
#         X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

#         # Fit scaler on training array (no column name issues)
#         scaler.fit(X_train)
#         X_train_scaled = scaler.transform(X_train)
#         X_test_scaled = scaler.transform(X_test)

#         model.fit(X_train_scaled, y_train)

#         train_accuracy = model.score(X_train_scaled, y_train)
#         test_accuracy = model.score(X_test_scaled, y_test)

#         is_trained = True
#         logger.info(f"Model trained. Train acc: {train_accuracy:.3f}, Test acc: {test_accuracy:.3f}")
#         return {
#             "status": "success",
#             "train_accuracy": round(train_accuracy, 3),
#             "test_accuracy": round(test_accuracy, 3),
#             "training_samples": len(X_train),
#             "test_samples": len(X_test),
#             "classes": model.classes_.tolist()
#         }

#     except HTTPException:
#         raise
#     except Exception as e:
#         logger.exception("Training error")
#         raise HTTPException(status_code=500, detail=f"Training failed: {str(e)}")

# # ---------- prediction ----------
# @app.post("/predict")
# async def predict_risk(request: PredictionRequest):
#     global model, scaler, is_trained

#     if not is_trained:
#         raise HTTPException(status_code=400, detail="Model not trained yet")

#     try:
#         data_dict = to_dict(request.data)
#         # compute hour robustly
#         try:
#             hour = datetime.fromisoformat(data_dict['timestamp'].replace('Z', '+00:00')).hour
#         except Exception:
#             try:
#                 hour = pd.to_datetime(data_dict.get('timestamp')).hour
#             except Exception:
#                 hour = datetime.utcnow().hour
#         data_dict['hour'] = hour

#         # Build feature vector in correct order and shape
#         features = np.array([[float(data_dict.get(col, 0.0)) for col in feature_columns]], dtype=float)

#         # Scale and predict
#         features_scaled = scaler.transform(features)
#         prediction_proba = model.predict_proba(features_scaled)[0]
#         prediction_class = int(model.predict(features_scaled)[0])

#         # Map model.classes_ -> probabilities (safe mapping if some classes absent)
#         classes_present = getattr(model, "classes_", np.array([]))
#         prob_map = {}
#         for i, cls in enumerate(classes_present):
#             prob_map[int(cls)] = float(prediction_proba[i])

#         # Build full-safe probabilities dict for Faible(0), Moyen(1), Élevé(2)
#         risk_labels = {0: "Faible", 1: "Moyen", 2: "Élevé"}
#         probabilities = {risk_labels[i]: prob_map.get(i, 0.0) for i in range(3)}

#         # Confidence: probability for predicted class if present, otherwise max prob
#         confidence = prob_map.get(prediction_class, float(np.max(prediction_proba)))

#         # Feature importance map
#         feature_importance = dict(zip(feature_columns, getattr(model, "feature_importances_", np.zeros(len(feature_columns)).tolist())))

#         factors = generate_risk_factors({**data_dict, 'hour': hour}, prediction_proba, feature_importance)

#         result = {
#             "level": risk_labels.get(prediction_class, "Faible"),
#             "confidence": float(confidence),
#             "probabilities": probabilities,
#             "factors": factors,
#             "source": "ML Model"
#         }
#         return result

#     except Exception as e:
#         logger.exception("Prediction error")
#         raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")

# # ---------- helper: explanation ----------
# def generate_risk_factors(data, probabilities, importance):
#     factors = []
#     # Temperature factor
#     t = data.get('temperature', 0)
#     if t > 40:
#         factors.append(f"🌡️ Température élevée ({t}°C)")
#     elif t < 0:
#         factors.append(f"🌡️ Température basse ({t}°C)")

#     # Humidity
#     h = data.get('humidity', 0)
#     if h > 80:
#         factors.append(f"💧 Humidité élevée ({h}%)")

#     # Time factor
#     hour = data.get('hour', 0)
#     if hour >= 20 or hour <= 6:
#         factors.append(f"🌙 Conduite nocturne ({hour}h)")

#     # Example location zone (Tunisia small bounding box)
#     if 36.8 <= data.get('latitude', 0) <= 36.81 and 10.18 <= data.get('longitude', 0) <= 10.19:
#         factors.append("📍 Zone urbaine dense")

#     max_prob = float(np.max(probabilities)) if len(probabilities) > 0 else 0.0
#     if max_prob > 0.8:
#         factors.append("🤖 Forte confiance du modèle")
#     elif max_prob < 0.6:
#         factors.append("🤖 Faible confiance du modèle")

#     return factors if factors else ["✅ Conditions optimales"]

# # ---------- save/load ----------
# @app.post("/save_model")
# async def save_model():
#     if not is_trained:
#         raise HTTPException(status_code=400, detail="No trained model to save")
#     try:
#         joblib.dump(model, 'vehicle_risk_model.joblib')
#         joblib.dump(scaler, 'scaler.joblib')
#         return {"status": "success", "message": "Model saved successfully"}
#     except Exception as e:
#         raise HTTPException(status_code=500, detail=f"Failed to save model: {str(e)}")

# @app.post("/load_model")
# async def load_model():
#     global model, scaler, is_trained
#     try:
#         model = joblib.load('vehicle_risk_model.joblib')
#         scaler = joblib.load('scaler.joblib')
#         is_trained = True
#         return {"status": "success", "message": "Model loaded successfully"}
#     except Exception as e:
#         raise HTTPException(status_code=500, detail=f"Failed to load model: {str(e)}")

# if __name__ == "__main__":
#     import uvicorn
#     uvicorn.run(app, host="0.0.0.0", port=8000)
# main.py
import os
import joblib
import logging
from datetime import datetime, timezone

from fastapi import FastAPI, HTTPException, Request, Body
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# ---------------------------
# Configuration / Filenames
# ---------------------------
MODEL_CANDIDATES = [
    "vehicle_risk_model.joblib",
    "vehicle_risk_model.pkl",
    "risk_model_cpu.pkl",   # your existing file
    "risk_model.pkl",
    "risk_model_gpu.pkl"
]
SCALER_FILE = "scaler.joblib"
ACCIDENTS_FILE = "accidents_data.pkl"  # you have this file too

# ---------------------------
# Logging
# ---------------------------
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ---------------------------
# App and CORS
# ---------------------------
app = FastAPI(title="Vehicle Risk Prediction API")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # for dev; restrict in production
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------------------------
# Globals
# ---------------------------
model = None
scaler = None          # may be None if no scaler saved
scaler_fitted = False
is_trained = False
feature_columns = ['temperature', 'humidity', 'latitude', 'longitude', 'altitude', 'hour']

accidents_df = None    # optional dataset for zone queries

# ---------------------------
# Pydantic models
# ---------------------------
class TrainingData(BaseModel):
    temperature: float
    humidity: float
    latitude: float
    longitude: float
    altitude: float = 0
    timestamp: str
    label: list = None  # optional one-hot [low,medium,high] or [high,medium,low] depending your convention

class PredictionData(BaseModel):
    temperature: float
    humidity: float
    latitude: float
    longitude: float
    altitude: float = 0
    timestamp: str

class TrainingRequest(BaseModel):
    data: list[TrainingData]

class PredictionRequest(BaseModel):
    data: PredictionData

# ---------------------------
# Helpers
# ---------------------------
def to_dict(item):
    """Handle Pydantic v2 (.model_dump) and v1 (.dict)"""
    if hasattr(item, "model_dump"):
        return item.model_dump()
    if hasattr(item, "dict"):
        return item.dict()
    return dict(item)

# try_load_model_and_scaler - replacement (paste over old function)
def try_load_model_and_scaler():
    """Attempt to load a model from known candidate filenames and a scaler if present.
       Also record expected feature counts for model and scaler to allow input adaptation.
    """
    global model, scaler, scaler_fitted, is_trained, model_n_features, scaler_n_features

    model_n_features = None
    scaler_n_features = None

    # Try models
    for fname in MODEL_CANDIDATES:
        if os.path.exists(fname):
            try:
                logger.info(f"Attempting to load model from '{fname}'")
                loaded = joblib.load(fname)
                if isinstance(loaded, tuple) and len(loaded) >= 1:
                    model = loaded[0]
                    if len(loaded) >= 2:
                        scaler = loaded[1]
                        scaler_fitted = True
                else:
                    model = loaded
                # record feature count if available
                model_n_features = getattr(model, "n_features_in_", None)
                if model_n_features is not None:
                    logger.info(f"Model expects {model_n_features} features (n_features_in_).")
                is_trained = True
                logger.info(f"✅ Loaded model from {fname}; model classes: {getattr(model, 'classes_', 'unknown')}")
                break
            except Exception as e:
                logger.warning(f"Failed to load model from {fname}: {e}")

    # Try scaler separately
    if scaler is None and os.path.exists(SCALER_FILE):
        try:
            scaler = joblib.load(SCALER_FILE)
            scaler_fitted = True
            scaler_n_features = getattr(scaler, "n_features_in_", None)
            logger.info("✅ Loaded scaler from scaler.joblib")
            if scaler_n_features is not None:
                logger.info(f"Scaler expects {scaler_n_features} features (n_features_in_).")
        except Exception as e:
            logger.warning(f"Failed to load scaler: {e}")
    else:
        if scaler is not None:
            scaler_n_features = getattr(scaler, "n_features_in_", None)

    # If scaler was loaded earlier as tuple with model, ensure scaler_n_features set
    if scaler_fitted and scaler_n_features is None and scaler is not None:
        scaler_n_features = getattr(scaler, "n_features_in_", None)

    # Try accidents dataset if present
    global accidents_df
    if os.path.exists(ACCIDENTS_FILE):
        try:
            accidents_df = joblib.load(ACCIDENTS_FILE)
            logger.info(f"✅ Loaded accidents data ({len(accidents_df)} rows)")
        except Exception as e:
            logger.warning(f"Failed to load accidents dataset: {e}")

# ---------------------------
# Startup event
# ---------------------------
@app.on_event("startup")
async def startup_event():
    global model, scaler, scaler_fitted, is_trained
    # Initialize a default model object so code paths won't fail if predict called before training,
    # but we only set is_trained=True if we loaded a real model.
    model = RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42)
    scaler = None
    scaler_fitted = False
    is_trained = False
    logger.info("ML Model placeholder initialized")

    # Try to load saved model / scaler / accidents dataset
    try_load_model_and_scaler()

# ---------------------------
# Root / Status
# ---------------------------
@app.get("/")
async def root():
    return {"message": "Vehicle Risk Prediction API", "status": "running"}

@app.get("/status")
async def get_status():
    return {
        "is_trained": is_trained,
        "model_type": type(model).__name__ if model is not None else None,
        "feature_columns": feature_columns,
        "scaler_loaded": scaler_fitted
    }

# ---------------------------
# Training endpoint
# ---------------------------
@app.post("/train")
async def train_model(request: TrainingRequest):
    global model, scaler, scaler_fitted, is_trained

    try:
        if len(request.data) < 10:
            raise HTTPException(status_code=400, detail="Insufficient training data (min 10 samples required)")

        rows = [to_dict(item) for item in request.data]
        df = pd.DataFrame(rows)

        # ensure timestamp and hour
        df['timestamp'] = pd.to_datetime(df['timestamp'], errors='coerce').fillna(pd.Timestamp.now())
        df['hour'] = df['timestamp'].dt.hour

        # Ensure feature columns present
        for col in feature_columns:
            if col not in df.columns:
                df[col] = 0.0

        X = df[feature_columns].astype(float).values

        # Build y robustly (supports one-hot label or fallback heuristic)
        labels = []
        for item in rows:
            lab = None
            if item.get('label') is not None:
                try:
                    lab = int(np.argmax(np.array(item['label'])))
                except Exception:
                    lab = None
            if lab is None:
                t = float(item.get('temperature', 0))
                h = float(item.get('humidity', 0))
                if t > 60 or h > 80:
                    lab = 2  # Élevé
                elif t > 40 or h > 70:
                    lab = 1  # Moyen
                else:
                    lab = 0  # Faible
            labels.append(lab)
        y = np.array(labels, dtype=int)

        # Split & scale
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

        scaler = StandardScaler()
        scaler.fit(X_train)
        X_train_scaled = scaler.transform(X_train)
        X_test_scaled = scaler.transform(X_test)

        model = RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42)
        model.fit(X_train_scaled, y_train)

        train_accuracy = model.score(X_train_scaled, y_train)
        test_accuracy = model.score(X_test_scaled, y_test)

        is_trained = True
        scaler_fitted = True

        logger.info(f"Model trained. Train acc: {train_accuracy:.3f}, Test acc: {test_accuracy:.3f}")
        return {
            "status": "success",
            "train_accuracy": round(float(train_accuracy), 3),
            "test_accuracy": round(float(test_accuracy), 3),
            "training_samples": int(len(X_train)),
            "test_samples": int(len(X_test)),
            "classes": model.classes_.tolist()
        }

    except HTTPException:
        raise
    except Exception as e:
        logger.exception("Training error")
        raise HTTPException(status_code=500, detail=f"Training failed: {str(e)}")

# ---------------------------
# Prediction endpoint
# Accepts either {"data": {...}} or {...} payloads (flexible)
# ---------------------------
# replacement predict endpoint (paste over your predict_risk function)
@app.post("/predict")
async def predict_risk(request: Request, payload: dict = Body(...)):
    global model, scaler, scaler_fitted, is_trained, model_n_features, scaler_n_features

    # Accept nested or direct payload
    body = payload
    data = body.get('data', body)

    # Build normalized dictionary with safe casting
    try:
        data_dict = {
            'temperature': float(data.get('temperature', 0.0)),
            'humidity': float(data.get('humidity', 0.0)),
            'latitude': float(data.get('latitude', 0.0)),
            'longitude': float(data.get('longitude', 0.0)),
            'altitude': float(data.get('altitude', 0.0)),
            'timestamp': data.get('timestamp', datetime.now(timezone.utc).isoformat())
        }
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Invalid input payload: {e}")

    # If not trained, return a clear fallback prediction (no 400)
    if not is_trained:
        t = data_dict['temperature']
        h = data_dict['humidity']
        if t > 60 or h > 80:
            level = "Élevé"; confidence = 0.9
        elif t > 40 or h > 70:
            level = "Moyen"; confidence = 0.6
        else:
            level = "Faible"; confidence = 0.5

        return {
            "level": level,
            "confidence": confidence,
            "probabilities": {"Faible": 0.0, "Moyen": 0.0, "Élevé": 0.0},
            "factors": ["fallback: model not trained/loaded"],
            "source": "fallback"
        }

    # compute hour safely
    try:
        hour = datetime.fromisoformat(data_dict['timestamp'].replace('Z', '+00:00')).hour
    except Exception:
        try:
            hour = int(pd.to_datetime(data_dict['timestamp']).hour)
        except Exception:
            hour = datetime.now(timezone.utc).hour
    data_dict['hour'] = hour

    # Build full-features vector from canonical order
    full_features = [float(data_dict.get(col, 0.0)) for col in feature_columns]
    full_arr = np.array([full_features], dtype=float)  # shape (1,6) in your config

    # Decide which features to pass depending on model_n_features (recorded at load)
    target_n = getattr(model, "n_features_in_", None)
    if model_n_features is not None:
        target_n = model_n_features

    # Fallback: use current canonical length if nothing known
    if target_n is None:
        target_n = full_arr.shape[1]

    # If model expects fewer features, select subset (assume same prefix order)
    if target_n == full_arr.shape[1]:
        features_for_model = full_arr
    else:
        # Try to pick the first target_n features from canonical list:
        if target_n <= len(feature_columns):
            indices = list(range(target_n))
            features_for_model = full_arr[:, indices]
            logger.info(f"Adapting input to model: selecting first {target_n} features out of {len(feature_columns)}")
        else:
            # model expects more features than we have (rare) — pad with zeros
            pad = np.zeros((1, target_n - full_arr.shape[1]))
            features_for_model = np.hstack([full_arr, pad])
            logger.warning(f"Padded feature vector from {full_arr.shape[1]} to {target_n} with zeros")

    # Try to scale using scaler if fitted and compatible
    try:
        if scaler_fitted and scaler is not None:
            scaler_expected = getattr(scaler, "n_features_in_", None)
            if scaler_expected is None or scaler_expected == features_for_model.shape[1]:
                features_scaled = scaler.transform(features_for_model)
            elif scaler_expected < features_for_model.shape[1]:
                # pick first scaler_expected columns to transform
                features_scaled = scaler.transform(features_for_model[:, :scaler_expected])
                logger.info("Scaler expects fewer features; using matching subset for scaling")
            else:
                # scaler expects more features than provided -> pad then transform
                pad = np.zeros((1, scaler_expected - features_for_model.shape[1]))
                features_scaled = scaler.transform(np.hstack([features_for_model, pad]))
                logger.info("Scaler expects more features; padded for transform")
        else:
            features_scaled = features_for_model
    except Exception as e:
        logger.warning(f"Scaler transform issue ({e}) — using raw features instead")
        features_scaled = features_for_model

    # Final predict
    try:
        prediction_proba = model.predict_proba(features_scaled)[0]
        prediction_class = int(model.predict(features_scaled)[0])
    except Exception as e:
        logger.exception("Prediction error")
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")

    # Build probability map safely from model.classes_ (may have fewer classes)
    classes_present = getattr(model, "classes_", np.array([]))
    prob_map = {}
    for i, cls in enumerate(classes_present):
        try:
            prob_map[int(cls)] = float(prediction_proba[i])
        except Exception:
            logger.debug("Skipping prob mapping for class index %s", i)

    risk_labels = {0: "Faible", 1: "Moyen", 2: "Élevé"}
    probabilities = {risk_labels[i]: prob_map.get(i, 0.0) for i in range(3)}
    confidence = prob_map.get(prediction_class, float(np.max(prediction_proba)))

    feature_importance = dict(zip(feature_columns, getattr(model, "feature_importances_", np.zeros(len(feature_columns)).tolist())))
    factors = generate_risk_factors({**data_dict, 'hour': hour}, prediction_proba, feature_importance)

    result = {
        "level": risk_labels.get(prediction_class, "Faible"),
        "confidence": float(confidence),
        "probabilities": probabilities,
        "factors": factors,
        "source": "ML Model"
    }
    return result


# ---------------------------
# Explanation helper
# ---------------------------
def generate_risk_factors(data, probabilities, importance):
    factors = []
    t = data.get('temperature', 0)
    if t > 40:
        factors.append(f"🌡️ Température élevée ({t}°C)")
    elif t < 0:
        factors.append(f"🌡️ Température basse ({t}°C)")

    h = data.get('humidity', 0)
    if h > 80:
        factors.append(f"💧 Humidité élevée ({h}%)")

    hour = data.get('hour', 0)
    if hour >= 20 or hour <= 6:
        factors.append(f"🌙 Conduite nocturne ({hour}h)")

    # Example geozone (Tunisia small bbox)
    lat = data.get('latitude', 0)
    lng = data.get('longitude', 0)
    if 36.8 <= lat <= 36.81 and 10.18 <= lng <= 10.19:
        factors.append("📍 Zone urbaine dense")

    max_prob = float(np.max(probabilities)) if len(probabilities) > 0 else 0.0
    if max_prob > 0.8:
        factors.append("🤖 Forte confiance du modèle")
    elif max_prob < 0.6:
        factors.append("🤖 Faible confiance du modèle")

    return factors if factors else ["✅ Conditions optimales"]

# ---------------------------
# Save / Load endpoints
# ---------------------------
@app.post("/save_model")
async def save_model():
    global model, scaler, is_trained
    if not is_trained:
        raise HTTPException(status_code=400, detail="No trained model to save")
    try:
        # Save model alone
        joblib.dump(model, "vehicle_risk_model.joblib")
        # Save scaler if fitted
        if scaler_fitted and scaler is not None:
            joblib.dump(scaler, SCALER_FILE)
        return {"status": "success", "message": "Model (and scaler if present) saved successfully"}
    except Exception as e:
        logger.exception("Failed to save model")
        raise HTTPException(status_code=500, detail=f"Failed to save model: {e}")

@app.post("/load_model")
async def load_model():
    global model, scaler, scaler_fitted, is_trained
    try:
        try_load_model_and_scaler()
        if not is_trained:
            raise HTTPException(status_code=500, detail="No model file found to load")
        return {"status": "success", "message": "Model loaded successfully", "classes": getattr(model, "classes_", None)}
    except HTTPException:
        raise
    except Exception as e:
        logger.exception("Failed to load model")
        raise HTTPException(status_code=500, detail=f"Failed to load model: {e}")

# ---------------------------
# Run
# ---------------------------
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
