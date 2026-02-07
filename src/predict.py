import joblib
import pandas as pd

def predict(input_csv, model_path="./Alzheimer's Disease Risk Prediction/models/pipeline.pkl"):
    model = joblib.load(model_path)
    data = pd.read_csv(input_csv)
    preds = model.predict(data)
    
    return preds
