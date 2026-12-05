"""Module 5 + 6: Flask routes, prediction, and prediction history (SQLite)."""
import json, sqlite3
from flask import Flask, render_template, request, redirect, url_for, abort, flash
import joblib, pandas as pd

app = Flask(__name__)
app.secret_key = "change-me"
DB = "predictions.db"
FEATURES = ["study_hours", "attendance", "prev_marks", "assignments"]
LIMITS = {"study_hours": (0, 16, "Study hours"), "attendance": (0, 100, "Attendance"),
          "prev_marks": (0, 100, "Previous marks"), "assignments": (0, 100, "Assignment completion")}
model = joblib.load("model/model.joblib")

def db():
    c = sqlite3.connect(DB); c.row_factory = sqlite3.Row; return c

with db() as c:
    c.execute("""CREATE TABLE IF NOT EXISTS predictions(
        id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT, study_hours REAL, attendance REAL,
        prev_marks REAL, assignments REAL, result TEXT, confidence REAL,
        created TEXT DEFAULT CURRENT_TIMESTAMP)""")

def metrics():
    try: return json.load(open("model/metrics.json"))
    except OSError: return None

@app.route("/")
def home():
    return render_template("index.html", m=metrics())

@app.route("/predict", methods=["POST"])
def predict():
    vals, errors = {}, []
    for k, (lo, hi, label) in LIMITS.items():            # Module 2: validation
        try:
            v = float(request.form.get(k, ""))
            if not lo <= v <= hi: raise ValueError
            vals[k] = v
        except ValueError:
            errors.append(f"{label} must be a number between {lo} and {hi}.")
    if errors:
        for e in errors: flash(e)
        return redirect(url_for("home") + "#predict")
    X = pd.DataFrame([vals], columns=FEATURES)
    result = model.predict(X)[0]
    conf = float(model.predict_proba(X).max()) * 100
    name = request.form.get("name", "").strip()[:60] or "Student"
    with db() as c:
        cur = c.execute("INSERT INTO predictions(name,study_hours,attendance,prev_marks,assignments,result,confidence)"
                        " VALUES(?,?,?,?,?,?,?)", (name, *vals.values(), result, conf))
    return redirect(url_for("result", rid=cur.lastrowid))

@app.route("/result/<int:rid>")
def result(rid):
    row = db().execute("SELECT * FROM predictions WHERE id=?", (rid,)).fetchone()
    if row is None: abort(404)
    return render_template("result.html", r=row)

@app.route("/history")
def history():
    rows = db().execute("SELECT * FROM predictions ORDER BY id DESC").fetchall()
    return render_template("history.html", rows=rows)

if __name__ == "__main__":
    app.run(debug=True)
