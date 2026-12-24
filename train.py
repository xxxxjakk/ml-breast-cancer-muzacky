import json, joblib, numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, ConfusionMatrixDisplay

data = load_breast_cancer(as_frame=True)
X, y = data.data, data.target  # 0=malignant, 1=benign
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
cv = StratifiedKFold(5, shuffle=True, random_state=42)

models = {
 "Logistic Regression": (LogisticRegression(max_iter=5000), {"clf__C":[0.01,0.1,1,10,100]}),
 "SVM": (SVC(), {"clf__C":[0.1,1,10], "clf__kernel":["linear","rbf"], "clf__gamma":["scale","auto"]}),
 "Random Forest": (RandomForestClassifier(random_state=42), {"clf__n_estimators":[100,200], "clf__max_depth":[None,5,10]}),
}
rows, best = [], {}
for name,(clf,grid) in models.items():
    pipe = Pipeline([("scaler",StandardScaler()),("clf",clf)])
    gs = GridSearchCV(pipe, grid, cv=cv, scoring="f1", n_jobs=-1).fit(X_tr,y_tr)
    p = gs.predict(X_te)
    rows.append({"Model":name,"Best Params":str({k.replace('clf__',''):v for k,v in gs.best_params_.items()}),
      "CV F1":round(gs.best_score_,4),"Accuracy":round(accuracy_score(y_te,p),4),
      "Precision":round(precision_score(y_te,p),4),"Recall":round(recall_score(y_te,p),4),"F1":round(f1_score(y_te,p),4)})
    best[name]=gs.best_estimator_
res = pd.DataFrame(rows); res.to_csv("hasil_model.csv",index=False); print(res.to_string())
top = res.sort_values(["CV F1","F1"],ascending=False).iloc[0]["Model"]
print("Model terbaik:",top)
joblib.dump(best[top],"model.joblib")
json.dump({"features":list(X.columns),"mean":X.mean().round(4).tolist(),"min":X.min().tolist(),"max":X.max().tolist(),"best":top},open("meta.json","w"))

res.set_index("Model")[["Accuracy","Precision","Recall","F1"]].plot.bar(figsize=(8,4.5),ylim=(0.9,1.0),rot=0)
plt.title("Perbandingan Performa Model (Data Uji)"); plt.tight_layout(); plt.savefig("perbandingan_model.png",dpi=150); plt.close()
ConfusionMatrixDisplay.from_estimator(best[top],X_te,y_te,display_labels=["Malignant","Benign"]); plt.title(f"Confusion Matrix - {top}"); plt.savefig("confusion_matrix.png",dpi=150); plt.close()
rf=best["Random Forest"].named_steps["clf"]
imp=pd.Series(rf.feature_importances_,index=X.columns).nlargest(10)[::-1]
imp.plot.barh(figsize=(8,4.5)); plt.title("10 Fitur Terpenting (Random Forest)"); plt.tight_layout(); plt.savefig("feature_importance.png",dpi=150); plt.close()
X.assign(target=y).describe().T.round(2).to_csv("eda.csv")
print(y.value_counts().to_dict(), X.shape)
