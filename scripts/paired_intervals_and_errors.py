#!/usr/bin/env python3
"""Pair-cluster bootstrap of fixed out-of-fold Week 12 prediction diagnostics.
The unit sampled is a complete benign/malicious twin pair, with the SAME sampled
pair indices used to compare models. This quantifies conditional sampling uncertainty,
NOT uncertainty from refitting models or from new withheld categories.
"""
import argparse,json,hashlib
from pathlib import Path
import numpy as np

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--diagnostics',required=True);ap.add_argument('--dataset',required=True);ap.add_argument('--output',required=True);ap.add_argument('--iterations',type=int,default=10000);ap.add_argument('--seed',type=int,default=20261019);a=ap.parse_args()
 data=json.loads(Path(a.diagnostics).read_text(encoding='utf-8'))
 ds=json.loads(Path(a.dataset).read_text(encoding='utf-8-sig'))
 sha=hashlib.sha256(Path(a.dataset).read_bytes()).hexdigest()
 if sha!=data['dataset']['sha256']:raise ValueError('Dataset hash mismatch')
 metadata={m['campaign_id']:m for m in ds['messages'] if m['channel'].lower()=='email'}
 campaigns={}
 for m in ds['messages']:
  campaigns.setdefault(m['campaign_id'],{})[m['channel'].lower()]=m['text']
 out={'source_sha256':sha,'source_diagnostics':Path(a.diagnostics).name,'iterations':a.iterations,'seed':a.seed,'method':'percentile 95% pair-cluster bootstrap on fixed OOF predictions; same sampled pair indices across models; models NOT refitted; LOCO category effects NOT resampled','results':{},'high_confidence_errors':{}}
 rng=np.random.default_rng(a.seed)
 for split in ('LOPO','LOCO'):
  entries={}
  for model in ('tfidf_fusion','action_paired'):
   p=data['results'][split][model]['pair_diagnostics']['pairs']
   entries[model]={r['pair_id']:r for r in p}
  ids=sorted(entries['tfidf_fusion'])
  if len(ids)!=100 or set(ids)!=set(entries['action_paired']): raise ValueError('Expected 100 matching pairs')
  acc={}
  for model in entries:
   v=[]
   for pid in ids:
    rec=entries[model][pid]
    v.append((int(rec['benign_probability']<.5)+int(rec['malicious_probability']>=.5))/2)
   acc[model]=np.array(v)
  draw=rng.integers(0,len(ids),size=(a.iterations,len(ids)))
  values={model:np.mean(x[draw],axis=1) for model,x in acc.items()}
  difference=values['action_paired']-values['tfidf_fusion']
  output={model:{'accuracy':float(x.mean()),'ci95':[float(t) for t in np.quantile(values[model],[.025,.975])]} for model,x in acc.items()}
  output['action_minus_tfidf']={'difference':float((acc['action_paired']-acc['tfidf_fusion']).mean()),'ci95':[float(t) for t in np.quantile(difference,[.025,.975])]}
  out['results'][split]=output
  err=[]
  for e in data['results'][split]['action_paired']['errors']['cases']:
   p=e['probability_malicious'];lab=e['actual_label']
   if (lab==0 and p>=.8) or (lab==1 and p<=.2):
    cid=e['campaign_id']
    err.append({**e,'email':campaigns[cid]['email'],'sms':campaigns[cid]['sms'],'confidence_wrong_class':round(p if lab==0 else 1-p,6)})
  out['high_confidence_errors'][split]=err
  print(split,output,'high_confidence_errors',len(err))
 dest=Path(a.output);dest.write_text(json.dumps(out,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
if __name__=='__main__':main()
