import sqlite3
import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import classification_report, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

# 1. Query merged procurement data from SQLite
conn = sqlite3.connect("data/expenses.db")
df = pd.read_sql("SELECT * FROM bills", conn)
conn.close()

X = df.drop(columns=["is_overcharge"])
y = df["is_overcharge"]

# 2. Stratified 80/20 split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 3. Leak-free preprocessing pipeline
num_cols = X.select_dtypes(include=["int64", "float64"]).columns.tolist()
cat_cols = X.select_dtypes(include=["object"]).columns.tolist()

num_pipe = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
])

cat_pipe = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
])

preprocessor = ColumnTransformer([
    ("num", num_pipe, num_cols),
    ("cat", cat_pipe, cat_cols),
])

# 4. Handle class imbalance with scale_pos_weight
imbalance_ratio = (y_train == 0).sum() / max((y_train == 1).sum(), 1)

model_pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", XGBClassifier(
        n_estimators=150,
        max_depth=5,
        learning_rate=0.08,
        scale_pos_weight=imbalance_ratio,
        random_state=42,
        eval_metric="logloss",
        n_jobs=-1,
    )),
])

model_pipeline.fit(X_train, y_train)

# 5. Evaluate on untouched 20% test set (60,000 invoices)
preds = model_pipeline.predict(X_test)
probs = model_pipeline.predict_proba(X_test)[:, 1]

print(f"Test F1-Score: {f1_score(y_test, preds):.4f}")
print(f"Test ROC-AUC:  {roc_auc_score(y_test, probs):.4f}")
print("\nClassification Report:\n", classification_report(y_test, preds))

joblib.dump(model_pipeline, "models/model.joblib")
print("Exported new procurement fraud model to models/model.joblib!")
