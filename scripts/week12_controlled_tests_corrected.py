#!/usr/bin/env python3
"""Week 12 preregistered-style diagnostic tests (exploratory, not sealed).
Run: python week12_controlled_tests.py --dataset 100_pairs.json --evaluator 'week11_all_in_one.py' --output week12_controlled_results.json
For each LOPO/LOCO fold refit the original model and each reduced-feature model on training data only.
Ablations remove groups of *derived features*, leaving texts, labels, pair membership unchanged.
A greeting normalization is a narrowly label-preserving held-out intervention.
"""
import argparse, importlib.util, hashlib, json, re
from pathlib import Path
from collections import defaultdict
import numpy as np
from sklearn.feature_extraction import DictVectorizer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import LeaveOneGroupOut

def module(path):
 s=importlib.util.spec_from_file_location('ev_week11',path);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m

def normalize_greeting(text):
 # Greeting text is not the business authorization/action. Only normalize greeting lines.
 return re.sub(r'(?im)^(hi|hello)\s+[a-z][a-z .-]*([,!])\s*$',r'Hello Colleague\2',text)

def choose_features(f, mode):
 if mode=='full':return f
 if mode=='no_entity':return {k:v for k,v in f.items() if not (k.startswith(('common_','conflict_','missing_','entity_agreement_')) or k.endswith('_total_entities'))}
 if mode=='no_overlap':return {k:v for k,v in f.items() if k not in ('policy_overlap','sms_coverage','policy_coverage','sequence')}
 if mode=='no_polarity':return {k:v for k,v in f.items() if k not in ('email_policy_neg','sms_neg','email_policy_pos','sms_pos','neg_disagreement','pos_disagreement')}
 if mode=='no_relation_flags':return {k:v for k,v in f.items() if not k.startswith(('relation_','sms_only_','policy_only_'))}
 if mode=='unary_only':
  unary_keys={'email_policy_neg','email_policy_pos','email_policy_len','policy_total_entities','sms_neg','sms_pos','sms_total_entities'}
  return {k:v for k,v in f.items() if k in unary_keys}
 raise ValueError(mode)

def metric(y,z,pairs,context):
 pred=z>=.5
 g=defaultdict(list)
 for i,p in enumerate(pairs):
  if context[i]:g[p].append(i)
 both=sum(len(ix)==2 and all(pred[j]==y[j] for j in ix) for ix in g.values())
 return {'accuracy':float(np.mean(pred==y)), 'false_positives':int(np.sum((pred==1)&(y==0))), 'false_negatives':int(np.sum((pred==0)&(y==1))), 'brier':float(np.mean((z-y)**2)), 'contextual_both_correct':both, 'contextual_total':len(g)}

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--dataset',required=True);ap.add_argument('--evaluator',required=True);ap.add_argument('--output',required=True);a=ap.parse_args()
 ev=module(a.evaluator);rows=ev.auth_read_dataset(a.dataset);n=len(rows)
 y=np.array([r['label'] for r in rows]);pairs=[r['pair'] for r in rows];context=[r['context'] for r in rows]
 modes=['full','no_entity','no_overlap','no_polarity','no_relation_flags','unary_only']
 fs=[ev.auth_features(r['email'],r['sms'])[0] for r in rows]
 out={'study':'Week12 controlled feature ablations and label-preserving greeting test', 'source_sha256':hashlib.sha256(Path(a.dataset).read_bytes()).hexdigest(),'scope':'Exploratory; feature families are correlated and were designed after dataset inspection; ablations are not causal proof of understanding','protocol':{'folds':'LOPO/LOCO, complete pair held out; scalers and feature vectorizers fit within train fold only','feature_groups':{'no_entity':'remove URL, email, number, calendar, currency agreement/conflict/count features','no_overlap':'remove lexical overlap/coverage/sequence features','no_polarity':'remove positive/negative regex flags and disagreements','no_relation_flags':'remove predefined relation_* sms_only_* policy_only_* features','unary_only':'reduced seven-feature representation excluding explicit comparison features; Email-policy clause selection remains SMS-conditioned, so this is not strictly single-channel'},'greeting_test':'replace standalone Hi/Hello greeting line with Hello Colleague in held-out data; same labels apply; not a general paraphrase robustness test'},'results':{}}
 for split,key in [('LOPO','pair'),('LOCO','category')]:
  groups=[r[key] for r in rows];p={mode:np.full(n,np.nan) for mode in modes};greeting=np.full(n,np.nan)
  for tr,te in LeaveOneGroupOut().split(np.arange(n),y,groups):
   for mode in modes:
    v=DictVectorizer();A=v.fit_transform([choose_features(fs[i],mode) for i in tr]).toarray();B=v.transform([choose_features(fs[i],mode) for i in te]).toarray()
    m=make_pipeline(StandardScaler(),LogisticRegression(C=.1,max_iter=2000,random_state=42));m.fit(A,y[tr]);p[mode][te]=m.predict_proba(B)[:,1]
    if mode=='full':
     altered=[ev.auth_features(normalize_greeting(rows[i]['email']),normalize_greeting(rows[i]['sms']))[0] for i in te]
     greeting[te]=m.predict_proba(v.transform(altered).toarray())[:,1]
  out['results'][split]={'modes':{mode:metric(y,z,pairs,context) for mode,z in p.items()},'greeting_normalization':{'n_changed_texts':sum((normalize_greeting(r['email'])!=r['email'] or normalize_greeting(r['sms'])!=r['sms']) for r in rows),'prediction_flips':int(np.sum((greeting>=.5)!=(p['full']>=.5))),'mean_absolute_probability_change':float(np.mean(abs(greeting-p['full']))),'accuracy_on_original_labels':float(np.mean((greeting>=.5)==y))},'full_prediction_reference':{'campaign_ids':[r['id'] for r in rows], 'probabilities':[float(z) for z in p['full']]}}
  print(split, {k:(round(v['accuracy'],3),v['contextual_both_correct']) for k,v in out['results'][split]['modes'].items()},out['results'][split]['greeting_normalization'],flush=True)
 Path(a.output).write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':main()
