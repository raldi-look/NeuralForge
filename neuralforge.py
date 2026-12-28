"""Reproducible machine learning experiment."""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from sklearn.ensemble import RandomForestClassifier,VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score,roc_auc_score,f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
COLS=["tenure","monthly","tickets","usage"]
def synthetic(n=1000,seed=12):
    rng=np.random.default_rng(seed)
    X=pd.DataFrame({"tenure":rng.integers(1,73,n),"monthly":rng.uniform(15,100,n),"tickets":rng.poisson(2,n),"usage":rng.uniform(10,250,n)})
    z=-.6-.025*X.tenure+.021*X.monthly+.32*X.tickets-.007*X.usage
    y=rng.binomial(1,1/(1+np.exp(-z)))
    return X,y
def train(n=1000):
    X,y=synthetic(n)
    a,b,c,d=train_test_split(X,y,test_size=.25,stratify=y,random_state=12)
    model=make_pipeline(SimpleImputer(strategy="median"),StandardScaler(),VotingClassifier([("logistic",LogisticRegression(max_iter=500)),("forest",RandomForestClassifier(n_estimators=100,random_state=12))],voting="soft"))
    model.fit(a,c); pred=model.predict(b);prob=model.predict_proba(b)[:,1]
    metrics={"accuracy":float(accuracy_score(d,pred)),"f1":float(f1_score(d,pred)),"roc_auc":float(roc_auc_score(d,prob)),"holdout_rows":len(b)}
    return model,metrics,{"mean":a.mean().to_dict(),"std":a.std().to_dict()}
def drift(reference,observations):
    return {col:round(abs(float(observations[col].mean())-reference["mean"][col])/max(reference["std"][col],1e-8),3) for col in COLS}
def main():
    parser=argparse.ArgumentParser(description=__doc__);sub=parser.add_subparsers(dest="cmd",required=True)
    t=sub.add_parser("train");t.add_argument("--out",type=Path,default=Path("artifacts"))
    q=sub.add_parser("predict");q.add_argument("--model",type=Path,required=True)
    for col in COLS: q.add_argument("--"+col,type=float,required=True)
    a=parser.parse_args()
    if a.cmd=="train":
        m,metrics,ref=train();a.out.mkdir(parents=True,exist_ok=True)
        joblib.dump(m,a.out/"model.joblib")
        (a.out/"metrics.json").write_text(json.dumps(metrics,indent=2))
        (a.out/"reference.json").write_text(json.dumps(ref,indent=2))
        print(json.dumps(metrics,indent=2))
    else:
        m=joblib.load(a.model);row=pd.DataFrame([{col:getattr(a,col) for col in COLS}])
        print(json.dumps({"demo_probability":float(m.predict_proba(row)[0,1])},indent=2))
if __name__=="__main__": main()
