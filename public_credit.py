"""Independent tabular evaluation on UCI Default of Credit Card Clients."""
import hashlib
import io
import json
import zipfile
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

URL = "https://archive.ics.uci.edu/static/public/350/default+of+credit+card+clients.zip"
SHA = "56c885f84457f6680f8438f02bfcdac9579323d8a94465ee5f26e32baa727602"


def main():
    path = Path("data/raw/uci_default.zip")
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(urlopen(URL,timeout=60).read())
    assert hashlib.sha256(path.read_bytes()).hexdigest() == SHA
    with zipfile.ZipFile(path) as archive:
        df = pd.read_excel(io.BytesIO(archive.read(archive.namelist()[0])),header=1)
    y = df.iloc[:,-1]
    x = df.drop(columns=[df.columns[-1],"ID","SEX","MARRIAGE","AGE","EDUCATION"])
    assert df.ID.is_unique and len(df)==30000
    output = pd.DataFrame(dict(id=df.ID,actual=y))
    models = {"logistic":make_pipeline(SimpleImputer(),StandardScaler(),LogisticRegression(max_iter=500)),
              "lightgbm":LGBMClassifier(n_estimators=100,num_leaves=15,learning_rate=.05,n_jobs=2,
                                        random_state=42,verbosity=-1)}
    metrics = {}
    for name,model in models.items():
        fold_scores = []
        for fold,(train,test) in enumerate(StratifiedKFold(5,shuffle=True,random_state=42).split(x,y)):
            model.fit(x.iloc[train],y.iloc[train])
            p = model.predict_proba(x.iloc[test])[:,1]
            output.loc[test,"fold"] = fold+1
            output.loc[test,name] = p
            fold_scores.append(roc_auc_score(y.iloc[test],p))
        p = output[name]
        metrics[name] = dict(roc_auc=roc_auc_score(y,p),average_precision=average_precision_score(y,p),
                             brier=brier_score_loss(y,p),fold_auc=fold_scores)
    Path("results").mkdir(exist_ok=True)
    output.to_csv("results/uci_predictions.csv.gz",index=False)
    report = dict(source=URL,sha256=SHA,n=len(y),defaults=int(y.sum()),features=list(x),metrics=metrics,
                  protocol="Fixed five-fold stratified out-of-fold predictions, one record per client, common outcome month.")
    Path("results/uci_metrics.json").write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))


if __name__ == "__main__":
    main()
