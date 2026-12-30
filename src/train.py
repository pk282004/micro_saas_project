import sqlite3
import pandas as pd
import joblib
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.metrics import classification_report , f1_score
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

# 1. Connect to data/expenses.db
conn=sqlite3.connect("data/expenses.db")

df=pd.read_sql_query("select * from bills",conn)

conn.close()

print(df.head())

df["pct_change"]=(df["billed_amount"]-df["expected_amount"]/df["expected_amount"])

x=df.drop("is_overcharge",axis=1)
y=df["is_overcharge"]

x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.2,random_state=42,stratify=y)

cat_cols = ["vendor"]
num_cols = ["expected_amount", "billed_amount", "pct_change", "active_seats", "days_since_last_login"]

preprocessor=ColumnTransformer(transformers=[("num",StandardScaler(),num_cols),
                                            ("col",OneHotEncoder(handle_unknown="ignore",sparse_output=False),cat_cols),
                                            ]
                                            )

model=Pipeline(steps=[("preprocessor",preprocessor),
                      ("classifier",XGBClassifier(n_estimators=200,max_depth=3,learning_rate=0.1,random_state=42)),

                     ]
                     )

model.fit(x_train,y_train)

y_pred=model.predict(x_test)

print(f"f1_score:{f1_score(y_test,y_pred):.4f}")
print(classification_report(y_test,y_pred))

joblib.dump(model,"models/model.joblib")
print("saved the model")