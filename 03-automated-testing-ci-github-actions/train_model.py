# =============================================================================
# train_model.py
# PURPOSE: Train a 5-feature Scikit-Learn tabular classification model
#          and serialize it to disk as a production model artifact.
#
# IN LAB 03 CONTEXT:
#   In an automated CI/CD pipeline, the CI runner either:
#   1. Downloads a validated model artifact from a Model Registry (e.g., MLflow, S3)
#   2. Or trains a fast baseline model to run automated integration & regression tests.
# =============================================================================

import joblib
from sklearn.datasets import make_classification
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

MODEL_PATH = "model.joblib"


def train_and_save_model(output_path: str = MODEL_PATH):
    """
    Trains a 5-feature binary classifier and serializes it via joblib.
    Fixed random_state ensures reproducible predictions across test runs.
    """
    print("⏳ Generating synthetic tabular dataset (1,000 samples, 5 features)...")
    X, y = make_classification(
        n_samples=1000,
        n_features=5,
        n_informative=3,
        n_redundant=1,
        random_state=42
    )

    print("⏳ Building Scikit-Learn Pipeline (StandardScaler -> RandomForestClassifier)...")
    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", RandomForestClassifier(n_estimators=10, random_state=42))
    ])

    print("⏳ Fitting model pipeline...")
    pipeline.fit(X, y)

    print(f"💾 Saving model artifact to '{output_path}'...")
    joblib.dump(pipeline, output_path)
    print("✅ Model artifact trained and saved successfully.")
    return pipeline


if __name__ == "__main__":
    train_and_save_model()
