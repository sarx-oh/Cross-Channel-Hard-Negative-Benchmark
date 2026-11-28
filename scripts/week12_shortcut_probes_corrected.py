#!/usr/bin/env python3
"""Week 12 controlled perturbation diagnostics. Run with numpy and scikit-learn.
python week12_shortcut_probes.py --dataset 100_pairs.json --evaluator 'week11_all_in_one.py' --baseline WEEK11_FULL_RESULTS.json --output week12_shortcut_results.json
Does not edit the source dataset. Ablated inputs lose valid ground-truth labels; report prediction changes, not ablation accuracy.
"""
import argparse, json, importlib.util, re, hashlib
from collections import defaultdict
from pathlib import Path
import numpy as np
from sklearn.feature_extraction import DictVectorizer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.pipeline import make_pipeline

def load_mod(path):
    spec=importlib.util.spec_from_file_location('week11',path)
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    return mod

def remove_subject(email):
    return re.sub(r'(?im)^subject:[^\n]*\n+', '', email, count=1)

def summarize(ref, alt):
    delta=alt-ref
    return {'n':len(ref),'mean_absolute_probability_change':float(np.mean(np.abs(delta))),
            'median_absolute_probability_change':float(np.median(np.abs(delta))),
            'prediction_flip_count':int(np.sum((ref>=.5)!=(alt>=.5))),
            'prediction_flip_rate':float(np.mean((ref>=.5)!=(alt>=.5))),
            'mean_signed_probability_change':float(np.mean(delta))}

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--dataset',required=True);ap.add_argument('--evaluator',required=True)
    ap.add_argument('--baseline',required=True);ap.add_argument('--output',required=True);ap.add_argument('--splits',choices=['both','LOPO','LOCO'],default='both');a=ap.parse_args()
    ev=load_mod(a.evaluator)
    rows=ev.auth_read_dataset(a.dataset)
    dataset_sha=hashlib.sha256(Path(a.dataset).read_bytes()).hexdigest()
    baseline=json.loads(Path(a.baseline).read_text(encoding='utf-8'))
    baseline_hash=baseline.get('dataset',{}).get('sha256') or baseline.get('source_sha256')
    assert baseline_hash==dataset_sha, 'Dataset hash mismatch'
    n=len(rows)
    out={'study':'Week 12 perturbation probes on Authorization→Action','dataset_sha256':dataset_sha,
         'protocol':{'training':'Week 11 paired structured features, standardized logistic regression C=0.1; same LOPO/LOCO training folds; train once per fold; compare perturbed and original held-out items',
                     'subject_removed':'Delete Email Subject header only; expected label preserving, but potential unusual distribution shift',
                     'email_replaced':'Replace Email with generic content; removes authorization context; ground-truth labels no longer valid',
                     'sms_replaced':'Replace SMS with generic content; removes requested action; ground-truth labels no longer valid',
                     'interpretation':'Do not compute accuracy on ablated inputs. Changes show model input sensitivity, not causal semantic comprehension or real-world generalization.',
                     'contextual_pair_gap':'Positive if P(malicious twin) exceeds P(benign twin) for identical-SMS contextual pair'},
         'results':{}}
    for split, grouping in [('LOPO','pair'),('LOCO','category')]:
        if a.splits!='both' and split!=a.splits: continue
        groups=[r[grouping] for r in rows]
        originals=np.full(n,np.nan)
        variants={k:np.full(n,np.nan) for k in ['subject_removed','email_replaced','sms_replaced']}
        for train_idx,test_idx in LeaveOneGroupOut().split(np.arange(n), [r['label'] for r in rows], groups):
            tr=[rows[i] for i in train_idx];te=[rows[i] for i in test_idx]
            vect=DictVectorizer()
            X=vect.fit_transform([ev.auth_features(r['email'],r['sms'])[0] for r in tr]).toarray()
            model=make_pipeline(StandardScaler(),LogisticRegression(C=0.1,max_iter=2000,random_state=42))
            model.fit(X,[r['label'] for r in tr])
            def p_for(records):
                M=vect.transform([ev.auth_features(r['email'],r['sms'])[0] for r in records]).toarray()
                return model.predict_proba(M)[:,list(model[-1].classes_).index(1)]
            originals[test_idx]=p_for(te)
            variations={
                'subject_removed':[dict(r,email=remove_subject(r['email'])) for r in te],
                'email_replaced':[dict(r,email='A follow-up message will arrive tomorrow.') for r in te],
                'sms_replaced':[dict(r,sms='Please complete the requested follow-up step.') for r in te]}
            for name,changed in variations.items(): variants[name][test_idx]=p_for(changed)
        assert np.isfinite(originals).all()
        # Accept either full Week 11 OOF predictions or Week 12 controlled full_prediction_reference.
        part=baseline['results'][split]
        if 'action_paired' in part and 'predictions' in part['action_paired']:
            reference={p['campaign_id']:p['probability_malicious'] for p in part['action_paired']['predictions']}
        elif 'full_prediction_reference' in part:
            q=part['full_prediction_reference']
            reference=dict(zip(q['campaign_ids'],q['probabilities']))
        else:
            raise ValueError('Baseline must be either full Week 11 results with predictions or controlled W12 results with full_prediction_reference. Week12 diagnostics lacks these fields.')
        if len(reference)!=len(rows):raise ValueError('Baseline prediction count mismatch')
        for i,r in enumerate(rows):
            if r['id'] not in reference: raise ValueError('Missing baseline campaign '+r['id'])
            if abs(originals[i]-reference[r['id']])>1e-8: raise ValueError('OOF predictions mismatch baseline: '+r['id'])
        contextual_pairs=defaultdict(list)
        for i,r in enumerate(rows):
            if r['context']: contextual_pairs[r['pair']].append(i)
        paired_deltas=[float(originals[next(i for i in indices if rows[i]['label']==1)]-originals[next(i for i in indices if rows[i]['label']==0)]) for indices in contextual_pairs.values()]
        out['results'][split]={'original':{'mean_p_malicious':float(np.mean(originals)),'contextual_pair_count':len(paired_deltas),'contextual_positive_margin_count':int(sum(x>0 for x in paired_deltas))},
                               'perturbations':{name:summarize(originals,vals) for name,vals in variants.items()},
                               'examples':[]}
        # Highest changes on altered email (informational, not scored as accuracy)
        order=np.argsort(-np.abs(variants['email_replaced']-originals))[:12]
        for i in order:
            out['results'][split]['examples'].append({'campaign_id':rows[i]['id'],'pair_id':rows[i]['pair'],'category':rows[i]['category'],'label_original':rows[i]['label'],
                'original_p':round(float(originals[i]),6),'email_replaced_p':round(float(variants['email_replaced'][i]),6),
                'subject_removed_p':round(float(variants['subject_removed'][i]),6),'sms_replaced_p':round(float(variants['sms_replaced'][i]),6)})
        print(split, out['results'][split]['perturbations'],flush=True)
    Path(a.output).write_text(json.dumps(out,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
    print('Saved:',a.output)
if __name__=='__main__':main()
