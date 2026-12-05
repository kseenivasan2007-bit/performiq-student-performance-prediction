"""Module 3 + 4: preprocess data, train Decision Tree, evaluate, save with Joblib."""
import json, os
import numpy as np, pandas as pd, joblib
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, confusion_matrix

FEATURES = ["study_hours", "attendance", "prev_marks", "assignments"]
CSV = "student_data.csv"

def make_demo_dataset(n=1200, seed=42):
    """Demo data. Replace student_data.csv with your own dataset for the final submission."""
    r = np.random.default_rng(seed)
    d = pd.DataFrame({
        "study_hours": r.uniform(0, 12, n).round(1),
        "attendance": r.uniform(30, 100, n).round(0),
        "prev_marks": r.uniform(15, 100, n).round(0),
        "assignments": r.uniform(10, 100, n).round(0)})
    s = (0.35*d.prev_marks + 0.25*d.attendance + 0.25*d.assignments
         + 1.2*d.study_hours + r.normal(0, 4, n))
    d["performance"] = np.where(s >= 72, "Good", np.where(s >= 55, "Average", "Poor"))
    d.to_csv(CSV, index=False)

if not os.path.exists(CSV):
    make_demo_dataset()

df = pd.read_csv(CSV)
print(df.info(), df.describe(), sep="\n")
df = df.drop_duplicates().dropna(subset=FEATURES + ["performance"])       # missing values
df = df[(df.attendance.between(0, 100)) & (df.prev_marks.between(0, 100))  # inconsistent values
        & (df.assignments.between(0, 100)) & (df.study_hours.between(0, 16))]

X, y = df[FEATURES], df["performance"]
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
clf = DecisionTreeClassifier(max_depth=5, random_state=42).fit(Xtr, ytr)
pred = clf.predict(Xte)
labels = ["Good", "Average", "Poor"]
acc = accuracy_score(yte, pred)
cm = confusion_matrix(yte, pred, labels=labels)
print("Accuracy:", round(acc, 3)); print(cm)

os.makedirs("model", exist_ok=True)
joblib.dump(clf, "model/model.joblib")
json.dump({"accuracy": round(acc*100, 1), "labels": labels, "confusion": cm.tolist(),
           "train_size": len(Xtr), "test_size": len(Xte), "algorithm": "Decision Tree"},
          open("model/metrics.json", "w"))
