import pandas as pd,numpy as np,joblib,sys,json
from pathlib import Path
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score,average_precision_score,roc_auc_score,confusion_matrix
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from features import features
root=Path(sys.argv[1]); out=Path(__file__).parent
read=lambda n:pd.read_csv(next(root.glob('*'+n+'.csv')))
a,b,p,q,s=[read(n) for n in ['train','test_unlabelled','partners','products','sample_submission']]; raw=len(a)
a=a.sort_values('submitted_at').drop_duplicates('claim_id'); d=pd.concat([a,b.sort_values('submitted_at').drop_duplicates('claim_id')],ignore_index=True).sort_values('submitted_at').reset_index(drop=True); X=features(d,p,q); y=d.is_fraud; month=d.submitted_at.str[:7]; known=y.notna() & d.source.eq('crm'); fit=known & (month<'2026-06'); val=known & month.eq('2026-06'); test=d.claim_id.isin(b.claim_id)
# Prespecified policy-aware model: downweight pre-policy observations, retain May examples.
w=np.where(month[fit].eq('2026-05'),5.,1.)
m=make_pipeline(StandardScaler(),LogisticRegression(max_iter=1000,C=.1)); m.fit(X.loc[fit],y[fit],logisticregression__sample_weight=w); pred=m.predict_proba(X.loc[val])[:,1]
e=d.loc[val,['claim_id','submitted_at','claim_amount_inr','is_fraud']].copy(); e['score']=pred; e['value']=pred*e.claim_amount_inr-(1-pred)*380; picked=e.sort_values('value',ascending=False).head(40); gross=float((picked.is_fraud*picked.claim_amount_inr).sum()); net=gross-float((1-picked.is_fraud).sum()*380); metrics=dict(n=len(e),positives=int(e.is_fraud.sum()),accuracy=accuracy_score(e.is_fraud,pred>=.5),baseline=float(1-e.is_fraud.mean()),ap=average_precision_score(e.is_fraud,pred),auc=roc_auc_score(e.is_fraud,pred),confusion=confusion_matrix(e.is_fraud,pred>=.5).tolist(),reviewed=len(picked),caught=int(picked.is_fraud.sum()),gross=gross,net=net,net_per_review=net/len(picked)); e.to_csv(out/'validation.csv',index=False)
m.fit(X.loc[known],y[known],logisticregression__sample_weight=np.where(month[known]>='2026-05',5.,1.)); scores=m.predict_proba(X.loc[test])[:,1]; lookup=pd.Series(scores,index=d.loc[test,'claim_id']); s['score']=s.claim_id.map(lookup); assert s.score.notna().all(); s.to_csv(out/'predictions.csv',index=False); queue=d.loc[test,['claim_id','submitted_at','claim_amount_inr']].copy(); queue['score']=scores; queue['value']=scores*queue.claim_amount_inr-(1-scores)*380; queue['month']=queue.submitted_at.str[:7]; queue=queue[queue.value>0].sort_values('value',ascending=False).groupby('month').head(40); queue.to_csv(out/'queue.csv',index=False); joblib.dump((m,p,q,d[['submitted_at','claim_id','partner_id','product_serial']]),out/'model.joblib'); (out/'metrics.json').write_text(json.dumps(metrics,indent=2)); print(metrics)
