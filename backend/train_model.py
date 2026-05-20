import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (
    classification_report, confusion_matrix, accuracy_score
)
import joblib
import json
import os

BASE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE, "..", "data")
MODEL_DIR = os.path.join(BASE, "model")
os.makedirs(MODEL_DIR, exist_ok=True)

# 1. Load & inspect
df = pd.read_csv(os.path.join(DATA_DIR, "crop_data.csv"))
print(f"Loaded {len(df)} rows, {df.columns.tolist()}")
print(f"Missing values:\n{df.isnull().sum()}\n")

# 2. Feature / target split
FEATURES = ["nitrogen", "phosphorus", "potassium", "temperature", "humidity", "ph", "rainfall"]
X = df[FEATURES]
y = df["crop"]

le = LabelEncoder()
y_encoded = le.fit_transform(y)

# 3. Train/test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded
)
print(f"Train: {len(X_train)}, Test: {len(X_test)}")

# 4. Train Random Forest
model = RandomForestClassifier(
    n_estimators=100,
    max_depth=15,
    min_samples_split=5,
    min_samples_leaf=2,
    random_state=42,
    n_jobs=-1,
)
model.fit(X_train, y_train)

# 5. Evaluate
y_pred = model.predict(X_test)
acc = accuracy_score(y_test, y_pred)
print(f"\nAccuracy: {acc:.4f} ({acc*100:.1f}%)")
print(f"\nClassification Report:\n{classification_report(y_test, y_pred, target_names=le.classes_)}")

# 6. Confusion matrix
cm = confusion_matrix(y_test, y_pred)
cm_data = {
    "labels": le.classes_.tolist(),
    "matrix": cm.tolist(),
}

# 7. Feature importance
importances = model.feature_importances_
fi_data = {
    "features": FEATURES,
    "importances": importances.tolist(),
    "sorted": sorted(
        zip(FEATURES, importances.tolist()),
        key=lambda x: x[1], reverse=True
    ),
}
print("\nFeature Importance:")
for feat, imp in fi_data["sorted"]:
    bar = "=" * int(imp * 50)
    print(f"  {feat:15s} {imp:.4f} {bar}")

# 8. Per-crop accuracy
report = classification_report(y_test, y_pred, target_names=le.classes_, output_dict=True)
per_crop = []
for crop in le.classes_:
    stats = report[crop]
    per_crop.append({
        "crop": crop,
        "precision": round(stats["precision"], 3),
        "recall": round(stats["recall"], 3),
        "f1": round(stats["f1-score"], 3),
        "support": int(stats["support"]),
    })

# 9. Save everything
joblib.dump(model, os.path.join(MODEL_DIR, "crop_model.pkl"))
joblib.dump(le, os.path.join(MODEL_DIR, "label_encoder.pkl"))

metadata = {
    "accuracy": round(acc, 4),
    "n_classes": len(le.classes_),
    "n_features": len(FEATURES),
    "features": FEATURES,
    "crops": le.classes_.tolist(),
    "train_size": len(X_train),
    "test_size": len(X_test),
    "confusion_matrix": cm_data,
    "feature_importance": fi_data,
    "per_crop_metrics": per_crop,
}
with open(os.path.join(MODEL_DIR, "metadata.json"), "w") as f:
    json.dump(metadata, f, indent=2)

print(f"\nModel saved to {MODEL_DIR}/")
print(f"Metadata saved to {MODEL_DIR}/metadata.json")
print(f"Classes: {le.classes_.tolist()}")
