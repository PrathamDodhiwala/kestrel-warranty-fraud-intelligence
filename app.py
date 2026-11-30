from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from pathlib import Path
import json,joblib,pandas as pd, math
from sklearn.metrics import roc_curve, precision_recall_curve, brier_score_loss
from sklearn.calibration import calibration_curve
from features import features
root=Path(__file__).parent
m,p,q,h=joblib.load(root/'model.joblib')
def predict(record):
 if not isinstance(record,dict): raise ValueError('Expected a JSON object')
 required=['claim_id','submitted_at','partner_id','sku','product_serial','days_since_purchase','claim_amount_inr','photo_attached','partner_inspected','customer_prior_claims']; missing=[k for k in required if k not in record];
 if missing: raise ValueError('Missing: '+', '.join(missing))
 for k in ['claim_id','partner_id','sku','product_serial','submitted_at']:
  if not isinstance(record[k],str) or not record[k].strip(): raise ValueError(k+' must be nonempty text')
 for k in ['claim_amount_inr','days_since_purchase','customer_prior_claims']:
  v=record[k]
  if isinstance(v,bool) or not isinstance(v,(int,float)) or not math.isfinite(v) or v<0: raise ValueError(k+' must be a finite nonnegative number')
  if k!='claim_amount_inr' and v!=int(v): raise ValueError(k+' must be an integer')
 for k in ['photo_attached','partner_inspected']:
  if record[k] not in ['Y','N']: raise ValueError(k+' must be Y or N')
 t=pd.Timestamp(record['submitted_at'])
 if pd.isna(t) or t.tzinfo is not None: raise ValueError('Use a valid local IST timestamp without offset')
 record=dict(record,submitted_at=t.strftime('%Y-%m-%d %H:%M:%S'))
 if record['partner_id'] not in set(p.partner_id) or record['sku'] not in set(q.sku): raise ValueError('Unknown partner or product SKU')
 past=h[(pd.to_datetime(h.submitted_at,format='mixed')<t) & (h.claim_id!=record['claim_id'])].drop_duplicates('claim_id'); d=pd.concat([past,pd.DataFrame([record])],ignore_index=True); x=features(d,p,q).tail(1); score=float(m.predict_proba(x)[0,1]); reasons=[]
 for key,label in [('serial_prior','Earlier matching normalized serials'),('no_photo','Photo missing'),('no_inspection','Inspection missing (may be policy permitted)'),('prior_claims','Earlier customer claims')]:
  if x.iloc[0][key]>0:
   if key=='no_inspection': label='Inspection absent — permitted by policy' if t>=pd.Timestamp('2026-05-01') and record['claim_amount_inr']<2000 else 'Required inspection absent'
   reasons.append(label+': '+str(int(x.iloc[0][key])))
 return {'score':score,'expected_net_inr':score*record['claim_amount_inr']-(1-score)*380,'reasons':reasons or ['No listed contextual flags; score is not proof of fraud'],'decision':'Shadow mode only; no automatic hold'}
class Handler(BaseHTTPRequestHandler):
 def do_GET(self):
  if self.path=='/data':
   data={'metrics':json.loads((root/'metrics.json').read_text()),'queue':pd.read_csv(root/'queue.csv').to_dict('records'),'total':len(pd.read_csv(root/'predictions.csv')),'diagnostics':json.loads((root/'diagnostics.json').read_text())}; self.send_response(200); self.send_header('Content-Type','application/json'); self.end_headers(); self.wfile.write(json.dumps(data).encode()); return
  self.send_response(200); self.send_header('Content-Type','text/html; charset=utf-8'); self.end_headers(); self.wfile.write((root/'index.html').read_bytes())
 def do_POST(self):
  try:
   if self.path!='/predict': raise ValueError('Use /predict')
   size=int(self.headers['Content-Length'])
   if not 0<size<=65536: raise ValueError('Request must be 1–65536 bytes')
   result=predict(json.loads(self.rfile.read(size))); status=200
  except Exception as e: result={'error':str(e)}; status=400
  self.send_response(status); self.send_header('Content-Type','application/json'); self.end_headers(); self.wfile.write(json.dumps(result).encode())
if __name__=='__main__': ThreadingHTTPServer(('127.0.0.1',8000),Handler).serve_forever()
