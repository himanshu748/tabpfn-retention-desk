"""Stress-test an Arena decision locally on customers outside the original split."""
import sys
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from tabpfn import TabPFNClassifier
import run

sessions = json.loads(Path("session.json").read_text())
df = pd.read_csv(sys.argv[1])
y = (df.pop("Churn") == "Yes").astype(int)
train, valid = train_test_split(df.index, train_size=1800, test_size=600,
                                stratify=y, random_state=0)
pool = df.index.difference(train.union(valid))
idx, hold = train_test_split(pool, train_size=600, test_size=1000,
                             stratify=y.loc[pool], random_state=551)
df = df.drop(columns="customerID")
df["TotalCharges"] = pd.to_numeric(df.TotalCharges, errors="coerce")
numeric = ["MonthlyCharges", "TotalCharges", "SeniorCitizen", "tenure"]
cats = df.drop(columns=numeric)
enc = OneHotEncoder(handle_unknown="ignore", sparse_output=False).fit(cats.loc[idx])
med = df.loc[idx, numeric].median()


def features(rows):
    nums = df.loc[rows, numeric].fillna(med)
    return np.column_stack([nums, enc.transform(cats.loc[rows])])


model = TabPFNClassifier(device="cpu", N_ensemble_configurations=3, seed=551)
model.fit(features(idx), y.loc[idx].to_numpy())
scores = np.concatenate([model.predict_proba(features(batch))[:, 1]
                         for batch in np.array_split(hold, 5)])
truth = y.loc[hold].to_numpy()
print("CPU TabPFN v1 | 600 context | 1000 test | seed", 551)
for cap in (200, 300, 400):
    decision = run.route(sessions, .26, cap)
    print("Arena", cap, decision)
    # A separate local challenger ranks by risk and stops below the cap.
    chosen = np.argsort(-scores, kind="stable")[:cap]
    hits = int(truth[chosen].sum())
    print("Local top-k", cap, "hits", hits, "missed", int(truth.sum())-hits,
          "precision", hits/cap, "random expectation", round(cap*truth.mean(), 1))
