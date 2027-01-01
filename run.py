from pathlib import Path
import json, io, zipfile, urllib.request, warnings
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
from sklearn.base import clone
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor, DummyClassifier
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier, HistGradientBoostingRegressor
from sklearn.model_selection import train_test_split, KFold, StratifiedKFold, TimeSeriesSplit, cross_val_score, cross_val_predict
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, roc_auc_score, average_precision_score, brier_score_loss, confusion_matrix, silhouette_score
from sklearn.inspection import permutation_importance
from sklearn.cluster import KMeans
from sklearn.calibration import CalibratedClassifierCV
import joblib

SEED = 42
plt.style.use("seaborn-v0_8-whitegrid")

def download_member(url, filename, local=None):
    """Read a user-supplied file/ZIP or download the official dataset."""
    if local:
        payload = Path(local).read_bytes()
    else:
        with urllib.request.urlopen(url, timeout=120) as response:
            payload = response.read()
    if zipfile.is_zipfile(io.BytesIO(payload)):
        with zipfile.ZipFile(io.BytesIO(payload)) as archive:
            matches = [n for n in archive.namelist() if n.rsplit("/",1)[-1].lower() == filename.lower()]
            if len(matches) != 1:
                raise ValueError(f"Expected one {filename}; found {matches}. Download the dataset manually.")
            return io.BytesIO(archive.read(matches[0]))
    return io.BytesIO(payload)

def audit(df, out):
    report = pd.DataFrame({"dtype": df.dtypes.astype(str), "missing": df.isna().sum(), "unique": df.nunique()})
    report.to_csv(out / "data_quality.csv")
    print(f"Rows: {len(df):,}; columns: {df.shape[1]}; exact duplicate rows: {df.duplicated().sum():,}")
    print(report.to_string())
    return report

def save_plot(out, name):
    plt.tight_layout()
    plt.savefig(out / name, dpi=150, bbox_inches="tight")
    plt.close()

def save_json(out, name, obj):
    (out / name).write_text(json.dumps(obj, indent=2, default=lambda x: x.item() if hasattr(x,"item") else str(x)), encoding="utf-8")

def metrics_reg(y, p):
    return {"mae": float(mean_absolute_error(y,p)), "rmse": float(np.sqrt(mean_squared_error(y,p))), "r2": float(r2_score(y,p))}

def bootstrap_mae(y, p, n=500):
    rng=np.random.default_rng(SEED)
    errors=np.abs(np.asarray(y)-np.asarray(p))
    return np.quantile([rng.choice(errors,len(errors),replace=True).mean() for _ in range(n)],[.025,.975]).tolist()

URL="https://archive.ics.uci.edu/static/public/144/statlog+german+credit+data.zip"
COLS=["checking","duration","credit_history","purpose","amount","savings","employment","installment_rate","personal_status_sex","other_debtors","residence_years","property","age","other_installment","housing","existing_credits","job","dependents","telephone","foreign_worker","risk"]
EXCLUDED=["risk","personal_status_sex","foreign_worker","age"]
def load_data(local=None):
    if local is None:
        try: raw=download_member(URL,"german.data")
        except Exception: raw=download_member("https://archive.ics.uci.edu/ml/machine-learning-databases/statlog/german/german.data","german.data")
    else: raw=download_member(URL,"german.data",local)
    df=pd.read_csv(raw,sep=r"\s+",header=None,names=COLS)
    if not set(df["risk"].unique())=={1,2}: raise ValueError("Unexpected target labels")
    df["risk"]=(df["risk"]==2).astype(int)
    return df

def make_candidates(X):
    nums=X.select_dtypes(include="number").columns.tolist()
    cats=[c for c in X if c not in nums]
    prep=ColumnTransformer([("num",Pipeline([("imp",SimpleImputer(strategy="median")),("scale",StandardScaler())]),nums),("cat",Pipeline([("imp",SimpleImputer(strategy="most_frequent")),("onehot",OneHotEncoder(handle_unknown="ignore"))]),cats)])
    models={"prior":DummyClassifier(strategy="prior"),"logistic":LogisticRegression(max_iter=1500),"random_forest":RandomForestClassifier(n_estimators=120,min_samples_leaf=5,random_state=SEED,n_jobs=1)}
    return {k:Pipeline([("prep",clone(prep)),("model",v)]) for k,v in models.items()}

def decision_metrics(y,p,t):
    tn,fp,fn,tp=confusion_matrix(y,np.asarray(p)>=t,labels=[0,1]).ravel()
    return {"threshold":float(t),"tn":int(tn),"fp":int(fp),"fn":int(fn),"tp":int(tp),"cost_per_record":float((fp+5*fn)/len(y)),"recall":float(tp/max(1,tp+fn)),"false_positive_rate":float(fp/max(1,fp+tn))}

def run(out,local=None):
    df=load_data(local); audit(df,out)
    df.groupby("risk")["amount"].agg(["size","median","mean"]).to_csv(out/"amount_by_risk.csv")
    X=df.drop(columns=EXCLUDED); y=df["risk"]
    Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=.25,stratify=y,random_state=SEED)
    cv=StratifiedKFold(5,shuffle=True,random_state=SEED)
    candidates=make_candidates(Xtr); rows=[]
    for name,m in candidates.items():
        s=cross_val_score(m,Xtr,ytr,cv=cv,scoring="roc_auc",n_jobs=1)
        rows.append({"model":name,"cv_auc":s.mean(),"cv_auc_sd":s.std()})
    scores=pd.DataFrame(rows).sort_values("cv_auc",ascending=False); scores.to_csv(out/"model_comparison.csv",index=False)
    best=scores.iloc[0]["model"]; calibrated=CalibratedClassifierCV(candidates[best],cv=3,method="sigmoid")
    oof=cross_val_predict(calibrated,Xtr,ytr,cv=cv,method="predict_proba",n_jobs=1)[:,1]
    thresholds=pd.DataFrame([decision_metrics(ytr,oof,t) for t in np.linspace(0,1,101)])
    thresholds.to_csv(out/"training_thresholds.csv",index=False)
    threshold=float(thresholds.loc[thresholds.cost_per_record.idxmin(),"threshold"])
    fitted=calibrated.fit(Xtr,ytr); p=fitted.predict_proba(Xte)[:,1]
    results={"selected_model":best,"test_roc_auc":roc_auc_score(yte,p),"test_average_precision":average_precision_score(yte,p),"test_brier":brier_score_loss(yte,p),"test_selected_threshold":decision_metrics(yte,p,threshold),"test_default_threshold":decision_metrics(yte,p,.5),"test_flag_all":decision_metrics(yte,p,0),"test_flag_none":decision_metrics(yte,p,1)}
    save_json(out,"metrics.json",results)
    ages=pd.cut(df.loc[Xte.index,"age"],[0,30,45,60,np.inf])
    subgroup=[]
    for group,idx in ages.groupby(ages,observed=True).groups.items():
        mask=Xte.index.isin(idx); subgroup.append({"age_band":str(group),"n":int(mask.sum()),**decision_metrics(yte[mask],p[mask],threshold)})
    pd.DataFrame(subgroup).to_csv(out/"subgroup_audit.csv",index=False)
    pd.DataFrame({"actual":yte,"probability":p,"flag":p>=threshold}).to_csv(out/"predictions.csv")
    imp=permutation_importance(fitted,Xte,yte,scoring="roc_auc",n_repeats=5,random_state=SEED)
    pd.DataFrame({"feature":Xte.columns,"auc_decrease":imp.importances_mean}).sort_values("auc_decrease",ascending=False).to_csv(out/"permutation_importance.csv",index=False)
    plt.figure(figsize=(7,4)); plt.plot(thresholds.threshold,thresholds.cost_per_record); plt.axvline(threshold,color="darkorange",ls="--"); plt.xlabel("Threshold"); plt.ylabel("OOF cost per applicant (relative units)"); save_plot(out,"threshold_optimization.png")
    joblib.dump({"model":fitted,"threshold":threshold},out/"model.joblib",compress=3)
    print(scores.to_string(index=False)); print(json.dumps(results,indent=2)); return results

if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser(description="Run the real-data analytical workflow")
    parser.add_argument("--data",default=None,help="Optional local dataset file or ZIP")
    parser.add_argument("--out",default="outputs")
    args=parser.parse_args()
    out=Path(args.out); out.mkdir(parents=True,exist_ok=True)
    run(out,args.data)
