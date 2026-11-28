#!/usr/bin/env python3
"""Week 12 diagnostics on Week 11 out-of-fold evaluation. Requires numpy, scikit-learn.
Usage: python week12_diagnostics.py --dataset 100_pairs.json --evaluator 'week11_all_in_one.py' --output week12_results.json
"""
import argparse, importlib.util, json, math, hashlib
from collections import defaultdict, Counter
from pathlib import Path
import numpy as np

def load_evaluator(path):
    spec = importlib.util.spec_from_file_location('week11_evaluator', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

def calibration(predictions, bins=10):
    y=np.array([p['label'] for p in predictions],dtype=float)
    prob=np.array([p['probability_malicious'] for p in predictions],dtype=float)
    bucket=np.minimum((prob*bins).astype(int),bins-1)
    breakdown=[]; ece=0.
    for b in range(bins):
        sel=bucket==b
        if not np.any(sel):continue
        meanp=float(prob[sel].mean()); rate=float(y[sel].mean())
        n=int(sel.sum()); ece+=n/len(y)*abs(meanp-rate)
        breakdown.append({'interval':[b/bins,(b+1)/bins], 'n':n,'mean_probability':meanp,'observed_malicious_rate':rate,'absolute_gap':abs(meanp-rate)})
    return {'brier_score':float(np.mean((y-prob)**2)), 'ece_10_equal_width':float(ece), 'bins':breakdown,
            'near_boundary_0_4_to_0_6':int(np.sum((prob>=0.4)&(prob<=0.6))),
            'high_confidence_errors_ge_0_8':int(np.sum(((y==0)&(prob>=0.8)) | ((y==1)&(prob<=0.2))))}

def error_cases(predictions, meta):
    return [dict(campaign_id=p['campaign_id'],pair_id=p['pair_id'],category=p['category'],
                 scenario=meta[p['campaign_id']]['scenario'],decisive_mechanism=meta[p['campaign_id']]['decisive_mechanism'],
                 actual_label=p['label'],predicted_label=p['prediction'],probability_malicious=p['probability_malicious'],
                 error_type=('false_positive' if p['label']==0 else 'false_negative'))
            for p in predictions if not p['correct']]

def paired_counterfactual(predictions, meta):
    groups=defaultdict(list)
    for p in predictions:groups[p['pair_id']].append(p)
    ans=[]
    for pair, members in sorted(groups.items()):
        if len(members)!=2:raise ValueError('Not exactly two campaigns for '+pair)
        benign=next(p for p in members if p['label']==0)
        malicious=next(p for p in members if p['label']==1)
        is_contextual=bool(meta[benign['campaign_id']].get('cross_channel_dependency'))
        ans.append({'pair_id':pair,'category':benign['category'],'contextual':is_contextual,
                    'benign_probability':benign['probability_malicious'],
                    'malicious_probability':malicious['probability_malicious'],
                    'margin_malicious_minus_benign':malicious['probability_malicious']-benign['probability_malicious'],
                    'both_correct':benign['correct'] and malicious['correct'],
                    'opposite_predictions':benign['prediction']!=malicious['prediction']})
    contextual=[r for r in ans if r['contextual']]
    return {'contextual_count':len(contextual),'contextual_both_correct':sum(r['both_correct'] for r in contextual),
            'contextual_opposite_prediction_count':sum(r['opposite_predictions'] for r in contextual),
            'contextual_positive_margin_rate':sum(r['margin_malicious_minus_benign']>0 for r in contextual)/len(contextual),
            'pairs':ans}

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--dataset',required=True);ap.add_argument('--evaluator',required=True)
    ap.add_argument('--output',required=True)
    a=ap.parse_args()
    original=json.loads(Path(a.dataset).read_text(encoding='utf-8-sig'))
    metadata={m['campaign_id']:m for m in original['messages'] if m['channel'].lower()=='email'}
    ev=load_evaluator(a.evaluator)
    full=ev.evaluate(a.dataset, {'25':None,'40':None})
    output={'study':'Week 12 false positives, calibration and cross-channel shortcut diagnostics',
            'scope':'Exploratory synthetic benchmark; human-review coverage documented cumulatively. Reuses Week 11 LOPO/LOCO implementations.',
            'dataset':full['dataset'], 'protocol':{'model_evaluation':'Same out-of-fold predictions and 0.5 threshold as Week 11',
            'calibration':'10 equal-width bins, Brier score, and ECE are descriptive out-of-fold diagnostics; no calibration model fitted',
            'shortcut_probe':'Contrast paired model against same-family email-only and SMS-only models; contextual identical-SMS twins; report directional probability margins. This is diagnostic evidence, not a causal proof of semantic understanding.',
            'no_data_mutation':True},'results':{}}
    for split in ['LOPO','LOCO']:
        output['results'][split]={}
        for name,item in full['results'][split].items():
            pred=item['predictions']
            pair=paired_counterfactual(pred,metadata)
            errors=error_cases(pred,metadata)
            output['results'][split][name]={
                'summary':item['summary'], 'calibration':calibration(pred),
                'errors':{'counts':dict(Counter(e['error_type'] for e in errors)),
                    'by_category':{cat:dict(Counter(e['error_type'] for e in errors if e['category']==cat)) for cat in sorted({p['category'] for p in pred})},
                    'cases':errors},
                'pair_diagnostics':pair}
        r=output['results'][split]
        f=r['tfidf_fusion']['summary']['all']['accuracy']
        s=r['action_paired']['summary']['all']['accuracy']
        output['results'][split]['model_comparison']={
            'action_paired_minus_tfidf_fusion_accuracy':s-f,
            'action_paired_minus_action_email_accuracy':s-r['action_email']['summary']['all']['accuracy'],
            'action_paired_minus_action_sms_accuracy':s-r['action_sms']['summary']['all']['accuracy'],
            'action_contextual_both_correct':r['action_paired']['pair_diagnostics']['contextual_both_correct'],
            'tfidf_contextual_both_correct':r['tfidf_fusion']['pair_diagnostics']['contextual_both_correct']}
        print(split, 'TF-IDF fusion',f, 'Action paired',s,
              'Action FP',r['action_paired']['errors']['counts'].get('false_positive',0),
              'FN',r['action_paired']['errors']['counts'].get('false_negative',0),flush=True)
    dest=Path(a.output);dest.parent.mkdir(parents=True,exist_ok=True)
    dest.write_text(json.dumps(output,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print('Saved:',dest)
if __name__=='__main__':main()
