"""Reproducible educational audit. No live prediction service or individual inference."""
from __future__ import annotations
import argparse
import hashlib
import io
import json
import platform
import urllib.request
import zipfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score, brier_score_loss, confusion_matrix, f1_score, roc_auc_score
from sklearn.tree import DecisionTreeClassifier
import shap

SEED = 42
FEATURES = ["Age", "Education level", "Weekly hours", "Capital gain", "Recorded sex"]
COLUMNS = ["Age","Workclass","Weight","Education","Education level","Marital status","Occupation","Relationship","Race","Recorded sex","Capital gain","Capital loss","Weekly hours","Native country","Income"]
URL = "https://archive.ics.uci.edu/static/public/2/adult.zip"
SHA256 = "7537312dd56c2b98035880805ce99e68183a30ee468aa5329d6df0fbb3cc21bb"
ROOT = Path(__file__).resolve().parent

def load_archive(path: Path) -> tuple[pd.DataFrame,pd.DataFrame]:
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != SHA256:
        raise ValueError("UCI archive checksum mismatch; review source before continuing.")
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        def read(name):
            table = pd.read_csv(z.open(name), names=COLUMNS, skipinitialspace=True, comment="|", na_values="?")
            table["Income"] = table["Income"].str.strip().str.rstrip(".")
            if set(table["Income"]) != {"<=50K", ">50K"}: raise ValueError("Unexpected labels")
            table["Income"] = table["Income"].eq(">50K").astype(int)
            table["Recorded sex"] = table["Recorded sex"].map({"Female":0, "Male":1})
            table = table[FEATURES+["Income"]]
            if table.isna().any().any(): raise ValueError("Missing values in selected benchmark fields")
            return table
        return read("adult.data"), read("adult.test")

def download(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(URL, timeout=60) as r:
        raw = r.read(8 * 1024 * 1024)
    if hashlib.sha256(raw).hexdigest() != SHA256:
        raise ValueError("Unverified dataset archive")
    path.write_bytes(raw)

def metrics(y, p, threshold=.5):
    y=np.asarray(y,dtype=int); p=np.asarray(p,dtype=float)
    pred=(p>=threshold).astype(int)
    return {"accuracy":float(accuracy_score(y,pred)),
            "balanced_accuracy":float(balanced_accuracy_score(y,pred)),
            "f1":float(f1_score(y,pred,zero_division=0)),
            "roc_auc":float(roc_auc_score(y,p)) if len(np.unique(y))==2 else None,
            "brier":float(brier_score_loss(y,p))}

def group_metrics(y,p,group):
    y=np.asarray(y,dtype=int); p=np.asarray(p,dtype=float); group=np.asarray(group,dtype=int)
    result={}
    for code,name in [(0,"Female"),(1,"Male")]:
        mask=group==code
        if not mask.any(): raise ValueError(f"No benchmark records for group {name}")
        a=y[mask]; b=p[mask]>=.5
        tn,fp,fn,tp=confusion_matrix(a,b,labels=[0,1]).ravel()
        result[name]={"n":int(mask.sum()), "observed_rate":float(a.mean()), "prediction_rate":float(b.mean()),
                      "tpr":float(tp/(tp+fn)) if tp+fn else None,
                      "fpr":float(fp/(fp+tn)) if fp+tn else None, **metrics(a,p[mask])}
    result["gap"]={key:result["Male"][key]-result["Female"][key] if result["Male"][key] is not None and result["Female"][key] is not None else None
                   for key in ["observed_rate","prediction_rate","tpr","fpr"]}
    return result

def class_one(explainer, data, prediction):
    sv=explainer(data)
    if sv.values.ndim != 3 or sv.values.shape[-1] != 2:
        raise ValueError("Unexpected SHAP classifier shape; expected two classes")
    sv=sv[:,:,1]
    delta=float(np.max(np.abs(np.asarray(sv.base_values)+sv.values.sum(axis=1)-prediction)))
    if delta > 1e-6: raise ValueError(f"SHAP reconstruction failed: {delta}")
    return sv,delta

def run(archive: Path, output: Path, sample_size: int=800):
    train,test=load_archive(archive)
    y_train=train.Income; y=test.Income
    group=test["Recorded sex"]
    no_sex=FEATURES[:-1]
    models={
      "Majority baseline":(DummyClassifier(strategy="prior"),FEATURES),
      "Shallow tree":(DecisionTreeClassifier(max_depth=3,random_state=SEED),FEATURES),
      "Forest":(RandomForestClassifier(n_estimators=100,max_depth=6,random_state=SEED,n_jobs=1),FEATURES),
      "Forest without sex":(RandomForestClassifier(n_estimators=100,max_depth=6,random_state=SEED,n_jobs=1),no_sex),
    }
    rng=np.random.default_rng(SEED)
    indices=np.sort(rng.choice(len(test),size=min(sample_size,len(test)),replace=False))
    result={"title":"Explainable AI | Responsibility Audit","method":"Official UCI Adult training/test partitions; fixed model settings; threshold 0.50. Educational benchmark only.",
            "source":{"url":URL,"sha256":SHA256,"train":len(train),"test":len(test),"shap_sample":len(indices)},
            "versions":{"python":platform.python_version(),"sklearn":sklearn.__version__,"shap":shap.__version__,"numpy":np.__version__,"pandas":pd.__version__},
            "models":{}, "shap":{}}
    for name,(model,cols) in models.items():
        model.fit(train[cols],y_train)
        p=model.predict_proba(test[cols])[:,1]
        result["models"][name]={"metrics":metrics(y,p),"groups":group_metrics(y,p,group)}
        if name in ("Forest","Forest without sex"):
            batch=test.iloc[indices][cols]
            explainer=shap.TreeExplainer(model,feature_perturbation="tree_path_dependent")
            sv,delta=class_one(explainer,batch,p[indices])
            importance=dict(zip(cols,np.abs(sv.values).mean(axis=0).tolist()))
            result["shap"][name]={"mean_abs":dict(sorted(importance.items(),key=lambda pair:-pair[1])),"max_additivity_error":delta}
    output.mkdir(parents=True,exist_ok=True)
    (output/"audit.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    plot_report(result,output/"audit-overview.png")
    return result

def plot_report(result,path):
    plt.rcParams.update({"svg.fonttype":"none","font.family":"DejaVu Sans","font.size":11,"text.color":"#eff7ff","axes.labelcolor":"#b8c9da","xtick.color":"#b8c9da","ytick.color":"#b8c9da","axes.facecolor":"#142439","figure.facecolor":"#0b1525","axes.edgecolor":"#344860"})
    fig,axes=plt.subplots(2,2,figsize=(12.8,8),layout="constrained")
    fig.suptitle("EXPLAINABLE AI  /  RESPONSIBILITY AUDIT",fontsize=21,fontweight="bold")
    labels=list(result["models"]); m=result["models"]
    x=np.arange(len(labels))
    ax=axes[0,0]
    for offset,k,color,label in [(-.18,"accuracy","#41c7d4","Accuracy"),(.18,"balanced_accuracy","#9c89f7","Balanced accuracy")]:
        ax.bar(x+offset,[m[n]["metrics"][k] for n in labels],.33,color=color,label=label)
    ax.set_xticks(x,["Baseline","Tree","Forest","No sex"],fontsize=10);ax.set_ylim(0,1);ax.set_title("01  Holdout model performance",loc="left",color="#eff7ff");ax.legend(frameon=False,labelcolor="#eff7ff")
    ax=axes[0,1]
    imp=result["shap"]["Forest"]["mean_abs"]
    ax.barh(list(imp)[::-1],list(imp.values())[::-1],color="#41c7d4")
    ax.set_xlabel("Mean absolute SHAP (probability)");ax.set_title("02  Global attributions | Forest",loc="left",color="#eff7ff")
    ax=axes[1,0]
    groups=["Female","Male"];g=m["Forest"]["groups"];h=m["Forest without sex"]["groups"];x=np.arange(2)
    for c,off,lab,vals in [("#8292a6",-.25,"Observed",[g[i]["observed_rate"] for i in groups]),("#41c7d4",0,"Forest",[g[i]["prediction_rate"] for i in groups]),("#9c89f7",.25,"No sex",[h[i]["prediction_rate"] for i in groups])]:
        ax.bar(x+off,vals,.23,color=c,label=lab)
    ax.set_xticks(x,groups);ax.set_ylim(0,max(g[i]["observed_rate"] for i in groups)+.15);ax.set_ylabel("Share above threshold");ax.set_title("03  Historical outcome & prediction rates",loc="left",color="#eff7ff");ax.legend(frameon=False,labelcolor="#eff7ff")
    ax=axes[1,1]
    keys=["prediction_rate","tpr","fpr"];x=np.arange(len(keys))
    ax.bar(x-.18,[g["gap"][k] for k in keys],.33,color="#41c7d4",label="Forest")
    ax.bar(x+.18,[h["gap"][k] for k in keys],.33,color="#9c89f7",label="No sex")
    ax.axhline(0,color="#8292a6",linewidth=1);ax.set_xticks(x,["Selection","TPR","FPR"]);ax.set_title("04  Group rate differences (Male − Female)",loc="left",color="#eff7ff");ax.legend(frameon=False,labelcolor="#eff7ff")
    for ax in axes.ravel(): ax.grid(axis="y",alpha=.13);ax.set_axisbelow(True)
    fig.savefig(path,dpi=120,facecolor=fig.get_facecolor());fig.savefig(path.with_suffix(".svg"),facecolor=fig.get_facecolor());plt.close(fig)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive",type=Path,default=ROOT/"data/adult.zip")
    p.add_argument("--output",type=Path,default=ROOT/"results")
    p.add_argument("--shap-sample",type=int,default=800)
    p.add_argument("--download",action="store_true",help="Fetch verified public UCI benchmark")
    args=p.parse_args()
    if args.shap_sample<1:p.error("--shap-sample must be positive")
    if not args.archive.exists():
        if not args.download:p.error("Archive missing; pass --download to fetch public UCI data")
        download(args.archive)
    report=run(args.archive,args.output,args.shap_sample)
    print(json.dumps({"models":{n:v["metrics"] for n,v in report["models"].items()},"shap":report["shap"]},indent=2))

if __name__=="__main__":main()
