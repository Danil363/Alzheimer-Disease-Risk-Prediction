from sklearn.model_selection import train_test_split
import joblib
import os

def train_model(model, df, model_path="./Alzheimer's Disease Risk Prediction/models/pipeline.pkl"):
    X = df.drop(['Diagnosis', 'DoctorInCharge'], axis=1)
    y = df['Diagnosis']

    x_train, x_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )


    model.fit(x_train, y_train)
    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    joblib.dump(model, model_path)

    return model, x_test, y_test
