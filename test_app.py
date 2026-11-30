import unittest, threading, urllib.request, urllib.error, json
from app import Handler,ThreadingHTTPServer
SAMPLE=dict(claim_id='DEMO-1',submitted_at='2026-10-01 12:00',partner_id='SP3160',sku='KH-AF-01',product_serial='DEMO123',days_since_purchase=90,claim_amount_inr=1800,photo_attached='N',partner_inspected='N',customer_prior_claims=1)
class Tests(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  cls.server=ThreadingHTTPServer(('127.0.0.1',0),Handler); threading.Thread(target=cls.server.serve_forever,daemon=True).start();cls.url='http://127.0.0.1:'+str(cls.server.server_port)
 @classmethod
 def tearDownClass(cls): cls.server.shutdown();cls.server.server_close()
 def post(self,r):
  try:
   with urllib.request.urlopen(urllib.request.Request(self.url+'/predict',data=json.dumps(r).encode(),headers={'Content-Type':'application/json'})) as f:return f.status,json.load(f)
  except urllib.error.HTTPError as e:return e.code,json.load(e)
 def test_sample(self):
  status,r=self.post(SAMPLE);self.assertEqual(status,200);self.assertAlmostEqual(r['score'],.4175,places=3);self.assertIn('permitted',str(r['reasons']))
 def test_invalid(self):
  for k,v in [('claim_amount_inr',-1),('customer_prior_claims',-1),('photo_attached','X'),('submitted_at','bad'),('sku','unknown'),('days_since_purchase',1.5),('claim_amount_inr','1800')]:
   with self.subTest(k=k):self.assertEqual(self.post(dict(SAMPLE,**{k:v}))[0],400)
  self.assertEqual(self.post({})[0],400);self.assertEqual(self.post([])[0],400)
 def test_data(self):
  with urllib.request.urlopen(self.url+'/data') as f:d=json.load(f)
  self.assertEqual(d['total'],2252);self.assertIn('roc',d['diagnostics']);self.assertLessEqual(max(sum(x['month']==m for x in d['queue']) for m in set(x['month'] for x in d['queue'])),40)
 def test_policy(self):
  status,r=self.post(dict(SAMPLE,claim_amount_inr=2000));self.assertEqual(status,200);self.assertIn('Required inspection absent',str(r['reasons']))
if __name__=='__main__':unittest.main()
