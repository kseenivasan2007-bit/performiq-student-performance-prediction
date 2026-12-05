# PerformIQ – Student Performance Prediction System
Python · Flask · Scikit-learn · SQLite · Bootstrap · Jinja2

    pip install -r requirements.txt
    python train_model.py     # trains the model, saves model/model.joblib + metrics
    python app.py             # open http://127.0.0.1:5000

To use your own data, put `student_data.csv` (columns: study_hours, attendance, prev_marks,
assignments, performance = Good/Average/Poor) in this folder before running train_model.py.
