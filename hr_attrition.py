import argparse
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report


def run_hr_attrition_model(data_path: str, target: str, out_dir: str):
    """Train and evaluate a logistic regression attrition model."""
    data_path = Path(data_path)
    out_dir = Path(out_dir)

    if not data_path.exists():
        raise FileNotFoundError(f"Data file not found: {data_path}")

    df = pd.read_csv(data_path)

    if target not in df.columns:
        raise ValueError(f"Target column '{target}' not found in data")

    # Encode categorical columns
    label_encoders = {}
    for col in df.select_dtypes(include=["object"]).columns:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col].astype(str))
        label_encoders[col] = le

    X = df.drop(columns=[target])
    y = df[target]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    model = LogisticRegression(max_iter=1000)
    model.fit(X_train, y_train)

    preds = model.predict(X_test)

    # Save results
    out_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"y_true": y_test, "y_pred": preds}).to_csv(
        out_dir / "predictions.csv", index=False
    )

    with open(out_dir / "report.txt", "w") as f:
        f.write(classification_report(y_test, preds))

    print(f"Results saved in {out_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="HR Attrition Prediction")
    parser.add_argument("--data", default="../Data/hr_data.csv", help="Path to HR data CSV")
    parser.add_argument("--target", default="Attrition", help="Target column for prediction")
    parser.add_argument("--out", default="../Screenshots/hr_model_results", help="Output folder")
    args = parser.parse_args()

    run_hr_attrition_model(args.data, args.target, args.out)
