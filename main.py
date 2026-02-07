from src.data_loader import load_data
from src.preprocessing import build_preprocessor
from src.model import build_model
from src.train import train_model
from src.evaluate import evaluate_model

def main():
    df = load_data("./Alzheimer's Disease Risk Prediction/data/train.csv")

    float_features = df.select_dtypes(include=["float64", "int64"]).columns
    float_features = float_features.drop("Diagnosis")

    preprocessor = build_preprocessor(float_features)
    model = build_model(preprocessor)

    model, x_test, y_test = train_model(model, df)
    evaluate_model(model, x_test, y_test)

if __name__ == "__main__":
    main()
