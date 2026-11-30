from pathlib import Path
p=Path(__file__).parent
import pandas as pd,json,numpy as np
from sklearn.metrics import roc_curve,precision_recall_curve,brier_score_loss
from sklearn.calibration import calibration_curve
e=pd.read_csv(p/'validation.csv'); y=e.is_fraud; z=e.score; f,t,_=roc_curve(y,z); pr,re,_=precision_recall_curve(y,z); obs,avg=calibration_curve(y,z,n_bins=5,strategy='quantile'); rows=[]
for k in [5,10,20,30,40]:
 r=e.nlargest(k,'value'); gross=float((r.is_fraud*r.claim_amount_inr).sum()); net=gross-380*float((1-r.is_fraud).sum()); rows.append(dict(k=k,caught=int(r.is_fraud.sum()),gross=gross,net=net,with_contact=net-260*k))
d=dict(roc=list(zip(f.tolist(),t.tolist())),pr=list(zip(re.tolist(),pr.tolist())),cal=list(zip(avg.tolist(),obs.tolist())),brier=brier_score_loss(y,z),scenarios=rows,prevalence=float(y.mean()),thresholds=[dict(threshold=v,precision=float(y[z>=v].mean()) if (z>=v).any() else 0,recall=float(y[z>=v].sum()/y.sum()),flagged=int((z>=v).sum())) for v in [.02,.05,.1,.2,.5]])
(p/'diagnostics.json').write_text(json.dumps(d)); print(rows)
