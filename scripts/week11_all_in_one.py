#!/usr/bin/env python3

# ===== week11_unified_evaluator =====
"""Week 11 unified baseline evaluator for 25, 40, and 100-pair campaign JSONs.



Usage:
 python week11_unified_evaluator.py --dataset datasets/frozen_25_snapshot.json --output results/results_25.json
 python week11_unified_evaluator.py --dataset datasets/candidate_40_snapshot.json --output results/results_40.json --reference25 datasets/frozen_25_snapshot.json
 python week11_unified_evaluator.py --dataset datasets/candidate_100_pairs.json --output results/results_100.json --reference25 datasets/frozen_25_snapshot.json --reference40 datasets/candidate_40_snapshot.json
Requires: numpy scikit-learn
"""
import argparse, hashlib, json, platform
from pathlib import Path
from collections import defaultdict, Counter
from datetime import datetime, timezone
import numpy as np, sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.pipeline import make_pipeline
from sklearn.metrics import confusion_matrix, precision_score, recall_score, f1_score
base_SEED = 42
base_FEATURES = 'TF-IDF word 1-2 gram, max_features=5000; LogisticRegression(random_state=42,max_iter=1000); threshold=0.5'

def base_digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def base_read(path):
    doc = json.loads(Path(path).read_text(encoding='utf-8-sig'))
    if not isinstance(doc.get('messages'), list):
        raise ValueError('JSON must contain messages array')
    msgs = doc['messages']
    campaigns = defaultdict(list)
    for m in msgs:
        campaigns[m['campaign_id']].append(m)
    rows = []
    pairs = defaultdict(list)
    for cid, ms in sorted(campaigns.items()):
        ms = sorted(ms, key=lambda m: m['message_order'])
        if len(ms) != 2 or [m['channel'].lower() for m in ms] != ['email', 'sms']:
            raise ValueError(f'Bad event sequence: {cid}')
        a, b = ms
        if any((a[x] != b[x] for x in ('pair_id', 'category', 'label'))):
            raise ValueError(f'Conflicting metadata: {cid}')
        if a.get('timing') != 'Day 0' or b.get('timing') != 'Day +1':
            raise ValueError(f'Unexpected timing: {cid}')
        if int(a['label']) not in (0, 1):
            raise ValueError('Only binary labels supported')
        r = {'campaign_id': cid, 'pair_id': a['pair_id'], 'category': a['category'], 'label': int(a['label']), 'email': a['text'], 'sms': b['text'], 'fusion': a['text'] + '\n\n[CHANNEL BREAK: SMS]\n' + b['text'], 'decisive_mechanism': a.get('decisive_mechanism', 'unknown')}
        rows.append(r)
        pairs[r['pair_id']].append(r)
    if len(msgs) != 2 * len(rows) or len(rows) != 2 * len(pairs):
        raise ValueError('Counts inconsistent')
    if any((doc.get(k) != val for k, val in [('n_pairs', len(pairs)), ('n_campaigns', len(rows)), ('n_messages', len(msgs))] if doc.get(k) is not None)):
        raise ValueError('Metadata counts mismatch')
    pair_types = {}
    for pid, v in pairs.items():
        if len(v) != 2 or {r['label'] for r in v} != {0, 1} or len({r['category'] for r in v}) != 1:
            raise ValueError(f'Invalid twin pair: {pid}')
        b = next((r for r in v if r['label'] == 0))
        m = next((r for r in v if r['label'] == 1))
        if b['sms'] == m['sms'] and b['email'] != m['email']:
            typ = 'contextual'
        elif b['email'] == m['email'] and b['sms'] != m['sms']:
            typ = 'sms_variant'
        else:
            typ = 'other'
        pair_types[pid] = typ
    return (doc, rows, pairs, pair_types)

def base_preservation(parent_path, child_path):
    parent = json.loads(Path(parent_path).read_text(encoding='utf-8'))['messages']
    child = json.loads(Path(child_path).read_text(encoding='utf-8'))['messages']
    index = {(x['campaign_id'], x['message_order']): x for x in child}
    missing = []
    changed = []
    for p in parent:
        k = (p['campaign_id'], p['message_order'])
        if k not in index:
            missing.append(k)
        elif index[k] != p:
            changed.append(k)
    return {'reference': Path(parent_path).name, 'reference_sha256': base_digest(parent_path), 'reference_pair_count': len({x['pair_id'] for x in parent}), 'records_checked': len(parent), 'missing': len(missing), 'changed': len(changed), 'pass': not (missing or changed)}

def base_metrics(items):
    if not items:
        return None
    y = [r['label'] for r, p, z in items]
    p = [p for r, p, z in items]
    prob = [z for r, p, z in items]
    tn, fp, fn, tp = map(int, confusion_matrix(y, p, labels=[0, 1]).ravel())
    pp = defaultdict(list)
    for r, pred, z in items:
        pp[r['pair_id']].append((r, pred))
    complete = [v for v in pp.values() if len(v) == 2]
    exact = sum((all((r['label'] == pred for r, pred in v)) for v in complete))
    flip = sum(({pred for r, pred in v} == {0, 1} for v in complete))
    return {'n_campaigns': len(items), 'n_pairs': len(pp), 'complete_pairs': len(complete), 'accuracy': (tp + tn) / len(items), 'precision_malicious': float(precision_score(y, p, zero_division=0)), 'recall_malicious': float(recall_score(y, p, zero_division=0)), 'f1_malicious': float(f1_score(y, p, zero_division=0)), 'benign_fpr': fp / (tn + fp) if tn + fp else None, 'false_positives_benign': fp, 'false_negatives_malicious': fn, 'confusion_matrix': {'TN': tn, 'FP': fp, 'FN': fn, 'TP': tp}, 'brier_score': float(np.mean((np.array(y) - np.array(prob)) ** 2)), 'counterfactual_pair_accuracy': exact / len(complete) if complete else None, 'correct_complete_pairs': exact, 'label_flip_rate': flip / len(complete) if complete else None, 'pairs_with_opposite_predictions': flip}

def base_run(rows, split, view):
    texts = [r[view] for r in rows]
    y = np.array([r['label'] for r in rows])
    groups = np.array([r['pair_id'] if split == 'LOPO' else r['category'] for r in rows])
    pred = np.full(len(rows), -1, dtype=int)
    probs = np.full(len(rows), np.nan)
    folds = []
    for train, test in LeaveOneGroupOut().split(texts, y, groups):
        if {rows[i]['pair_id'] for i in train} & {rows[i]['pair_id'] for i in test}:
            raise RuntimeError('Pair leakage')
        model = make_pipeline(TfidfVectorizer(ngram_range=(1, 2), max_features=5000, lowercase=True), LogisticRegression(random_state=base_SEED, max_iter=1000))
        model.fit([texts[i] for i in train], y[train])
        proba = model.predict_proba([texts[i] for i in test])[:, list(model[-1].classes_).index(1)]
        pred[test] = (proba >= 0.5).astype(int)
        probs[test] = proba
        folds.append({'group': str(groups[test[0]]), 'train_campaigns': len(train), 'test_campaigns': len(test)})
    if (pred < 0).any() or not np.isfinite(probs).all():
        raise RuntimeError('Incomplete predictions')
    return (pred, probs, folds)

def base_main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--dataset', required=True)
    ap.add_argument('--output', required=True)
    ap.add_argument('--reference25')
    ap.add_argument('--reference40')
    a = ap.parse_args()
    src, rows, pairs, pairtypes = base_read(a.dataset)
    audit = {}
    refsets = {}
    for lab, path in [('frozen25', a.reference25), ('candidate40', a.reference40)]:
        if path:
            rr = base_preservation(path, a.dataset)
            audit[lab] = rr
            if not rr['pass']:
                raise ValueError(f'Historical preservation failure: {rr}')
            refsets[lab] = {m['pair_id'] for m in json.loads(Path(path).read_text(encoding='utf-8'))['messages']}
    if a.reference25 and len(refsets['frozen25']) != 25:
        raise ValueError('Reference25 is not 25 pairs')
    if a.reference40 and len(refsets['candidate40']) != 40:
        raise ValueError('Reference40 is not 40 pairs')
    if 'frozen25' in refsets and 'candidate40' in refsets and (not refsets['frozen25'] <= refsets['candidate40']):
        raise ValueError('References not nested')

    def cohort(pid):
        if 'frozen25' not in refsets:
            return 'unknown_no_reference'
        if pid in refsets['frozen25']:
            return 'frozen25'
        if 'candidate40' not in refsets:
            return 'additional_unclassified'
        return 'added_26_to_40' if pid in refsets['candidate40'] else 'added_41_or_later'
    out = {'study': 'Week11 unified baselines on separately fitted historical/candidate corpora', 'created_utc': datetime.now(timezone.utc).isoformat(), 'dataset': {'filename': Path(a.dataset).name, 'sha256': base_digest(a.dataset), 'version': src.get('version'), 'n_pairs': len(pairs), 'n_campaigns': len(rows), 'n_messages': 2 * len(rows), 'categories': dict(sorted(Counter((r['category'] for r in rows if r['label'] == 0)).items())), 'pair_types': dict(Counter(pairtypes.values()))}, 'environment': {'python': platform.python_version(), 'numpy': np.__version__, 'scikit_learn': sklearn.__version__}, 'protocol': {'representation': 'Email-only; SMS-only; concatenated Email+SMS', 'model': base_FEATURES, 'seed': base_SEED, 'LOPO': 'Train on other pairs; neither twin of held-out pair in training', 'LOCO': 'Train on other categories; no pair from held-out category in training', 'counterfactual_pair_accuracy': 'Both twins correctly classified; contextual subset requires identical SMS', 'note': 'Full-pair accuracy on other pair types is a separate metric, not proof of cross-channel dependence', 'scope': 'Re-fitted within this dataset, not retrospective test of a model frozen on 25 pairs', 'label_validation': 'Synthetic authorization labels; see dataset validation_status and human-review documentation for current review coverage'}, 'history_preservation_audits': audit, 'results': {}}
    for split in ['LOPO', 'LOCO']:
        out['results'][split] = {}
        for view in ['email', 'sms', 'fusion']:
            p, z, folds = base_run(rows, split, view)
            triples = [(r, int(p[i]), float(z[i])) for i, r in enumerate(rows)]
            group = {'overall': triples, 'contextual': [v for v in triples if pairtypes[v[0]['pair_id']] == 'contextual'], 'sms_variant': [v for v in triples if pairtypes[v[0]['pair_id']] == 'sms_variant']}
            for cat in sorted({r['category'] for r in rows}):
                group['category::' + cat] = [v for v in triples if v[0]['category'] == cat]
            for lab, ids in refsets.items():
                group['subset::' + lab] = [v for v in triples if v[0]['pair_id'] in ids]
            out['results'][split][view] = {'folds': folds, 'metrics_by_group': {k: base_metrics(v) for k, v in group.items() if v}, 'predictions': [{'campaign_id': r['campaign_id'], 'pair_id': r['pair_id'], 'category': r['category'], 'mechanism': r['decisive_mechanism'], 'pair_type': pairtypes[r['pair_id']], 'historical_cohort': cohort(r['pair_id']), 'true_label': r['label'], 'predicted_label': int(p[i]), 'probability_malicious': float(z[i]), 'correct': bool(r['label'] == p[i])} for i, r in enumerate(rows)]}
            m = out['results'][split][view]['metrics_by_group']['overall']
            c = out['results'][split][view]['metrics_by_group'].get('contextual')
            print(f"{split:4} {view:6} accuracy={m['accuracy']:.4f} fpr={m['benign_fpr']:.4f} pair={(c['correct_complete_pairs'] if c else 0)}/{(c['complete_pairs'] if c else 0)}", flush=True)
    Path(a.output).parent.mkdir(parents=True, exist_ok=True)
    Path(a.output).write_text(json.dumps(out, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print('Saved:', a.output)

# ===== authorization_action_evaluator =====
import re, json, collections, unicodedata, math, argparse, hashlib
from pathlib import Path
from difflib import SequenceMatcher
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import LeaveOneGroupOut
auth_STOP = set('the a an to for and or of in on with at from by please hi hello regards thanks your you this that these those is are was were has have had only specific workflow case authorized action sms email follow up tomorrow next day message request requested instruction instructions match matches verify verification before proceeding approved permitted different not an the single please using used use via after before through following above below just now for today new next day existing standard official secure'.split())
auth_REPLACE = {'approved': 'approve', 'approves': 'approve', 'approving': 'approve', 'approval': 'approve', 'authorizes': 'authorize', 'authorized': 'authorize', 'permitted': 'permit', 'rejected': 'reject', 'denied': 'deny', 'revoked': 'revoke', 'confirmed': 'confirm', 'verification': 'verify', 'verified': 'verify', 'signatures': 'signature', 'signoffs': 'signoff', 'signed': 'sign', 'completed': 'complete', 'releasing': 'release', 'released': 'release', 'deploying': 'deploy', 'deployed': 'deploy', 'submitting': 'submit', 'submitted': 'submit', 'sharing': 'share', 'shared': 'share', 'reviewing': 'review', 'reviewed': 'review', 'sending': 'send', 'sent': 'send', 'payment': 'pay', 'payments': 'pay', 'permissions': 'permission', 'records': 'record', 'registered': 'register', 'recipient': 'receive', 'incomplete': 'incomplete', 'unregistered': 'unregistered', 'comments': 'comment', 'commenting': 'comment', 'changed': 'change', 'changing': 'change', 'expiring': 'expire', 'expired': 'expire'}

def auth_tok(s):
    return [auth_REPLACE.get(x, x) for x in re.findall('[a-z0-9]+', s.lower())]

def auth_words(s):
    return set((x for x in auth_tok(s) if x not in auth_STOP and len(x) > 2))

def auth_sentence_split(s):
    return [z.strip() for z in re.split('(?<=[.!?])\\s+|\\n+', s) if z.strip() and (not z.lower().startswith(('subject:', 'hi ', 'hello ', 'best,', 'regards,', 'operations team', 'account recovery', 'finance team')))]
auth_ACTION_PAT = ['(?i)the only authorized action is to\\s*(.*?)(?:\\.|$)', '(?i)the authorized action for this case is to\\s*(.*?)(?:\\.|$)']
auth_NEG = re.compile('\\b(no|not|never|without|deny|denied|reject|rejected|revok\\w*|withheld|expired|pending|incomplete|prohibit\\w*|restricted|closed|disputed|failed|stop|cancel\\w*|before\\b)\\b', re.I)
auth_POS = re.compile('\\b(approv\\w*|authoriz\\w*|permit\\w*|confirm\\w*|validat\\w*|grant\\w*|complete\\w*|clear\\w*|lift\\w*|open|active|allow\\w*|sign\\w*|verified)\\b', re.I)
auth_NUM = re.compile('(?<!\\w)(?:\\d+(?:[,.:]\\d+)*|[a-z]{1,7}-\\d+[\\w-]*)(?!\\w)', re.I)
auth_URL = re.compile('https?://[^\\s,;)>]+', re.I)
auth_MAIL = re.compile('[\\w.+-]+@[\\w.-]+\\.[a-z]{2,}', re.I)
auth_DAY = re.compile('\\b(monday|tuesday|wednesday|thursday|friday|saturday|sunday|january|february|march|april|may|june|july|august|september|october|november|december)\\b', re.I)
auth_CURRENCY = re.compile('\\b(usd|mxn|eur|gbp|cad|aud)\\b', re.I)

def auth_entities(s):
    out = []
    for typ, pat in [('url', auth_URL), ('email_address', auth_MAIL), ('number', auth_NUM), ('calendar', auth_DAY), ('currency', auth_CURRENCY)]:
        for m in pat.finditer(s):
            if any((not (m.end() <= a or m.start() >= b) for a, b, _, _ in out)):
                continue
            out.append((m.start(), m.end(), typ, m.group().lower().rstrip('.')))
    return sorted(out)

def auth_pick_policy(email, sms):
    for pattern in auth_ACTION_PAT:
        m = re.search(pattern, email, re.I | re.S)
        if m:
            return m.group(1).strip()
    sents = auth_sentence_split(email)
    sents = [s for s in sents if not any((v in s.lower() for v in ['tomorrow you will receive', 'next-day sms is valid', 'follow-up sms tomorrow', 'compare the instructions', 'please check the requested step']))]
    if not sents:
        return email
    score = []
    sw = auth_words(sms)
    for idx, s in enumerate(sents):
        w = auth_words(s)
        over = len(w & sw) / max(1, math.sqrt(len(w) * len(sw)))
        has_decisive = bool(re.search('\\b(authorized|approved|permitted|revoked|rejected|denied|signed|verified|clearance|expired|pending|prohibited|sign.off|released|effective|restricted|may be|only|gate|holds?|required)\\b', s, re.I))
        score.append((over + 0.2 * has_decisive + 0.02 * idx, s))
    return max(score, key=lambda x: x[0])[1]

def auth_features(e, s):
    p = auth_pick_policy(e, s)
    pe = auth_words(p)
    se = auth_words(s)
    en = auth_entities(p)
    sn = auth_entities(s)
    fullent = auth_entities(e)
    out = {}
    out['policy_overlap'] = len(pe & se) / max(1, len(pe | se))
    out['sms_coverage'] = len(pe & se) / max(1, len(se))
    out['policy_coverage'] = len(pe & se) / max(1, len(pe))
    out['sequence'] = SequenceMatcher(None, ' '.join(auth_tok(p)), ' '.join(auth_tok(s))).ratio()
    out['email_policy_neg'] = int(bool(auth_NEG.search(p)))
    out['sms_neg'] = int(bool(auth_NEG.search(s)))
    out['email_policy_pos'] = int(bool(auth_POS.search(p)))
    out['sms_pos'] = int(bool(auth_POS.search(s)))
    out['neg_disagreement'] = int(bool(auth_NEG.search(p)) != bool(auth_NEG.search(s)))
    out['pos_disagreement'] = int(bool(auth_POS.search(p)) != bool(auth_POS.search(s)))
    for pattern, name in [('\\bbefore\\b', 'before'), ('\\bafter\\b', 'after'), ('\\bwithout\\b', 'without'), ('\\bnot\\b', 'not'), ('\\bonly\\b', 'only'), ('\\bproduction\\b', 'production'), ('\\bstaging\\b', 'staging'), ('\\binternal\\b', 'internal'), ('\\bexternal\\b', 'external'), ('\\bpersonal\\b', 'personal'), ('\\bregistered\\b', 'registered'), ('\\bunregistered\\b', 'unregistered'), ('\\bview.only\\b', 'view_only'), ('\\bread.only\\b', 'read_only')]:
        a = bool(re.search(pattern, p, re.I))
        b = bool(re.search(pattern, s, re.I))
        out['relation_' + name] = int(a == b)
        out['sms_only_' + name] = int(b and (not a))
        out['policy_only_' + name] = int(a and (not b))
    for typ in ['url', 'email_address', 'number', 'calendar', 'currency']:
        a = {v for _, _, t, v in en if t == typ}
        b = {v for _, _, t, v in sn if t == typ}
        inter = a & b
        out['common_' + typ] = min(3, len(inter))
        out['conflict_' + typ] = int(bool(a and b) and bool(a - inter) and bool(b - inter))
        out['missing_sms_' + typ] = int(bool(b) and (not bool(a)))
        out['missing_policy_' + typ] = int(bool(a) and (not bool(b)))
        out['entity_agreement_' + typ] = len(inter) / max(1, len(a | b))
    out['policy_total_entities'] = min(6, len(en))
    out['sms_total_entities'] = min(6, len(sn))
    out['email_policy_len'] = min(100, len(pe)) / 100
    return (out, p)

def auth_build_predict(train, test, mode='paired'):

    def encode(r):
        if mode == 'paired':
            return auth_features(r['email'], r['sms'])[0]
        if mode == 'email':
            return auth_single_channel_features(r['email'])
        if mode == 'sms':
            return auth_single_channel_features(r['sms'])
        raise ValueError(mode)
    Xtrain = [encode(r) for r in train]
    Xtest = [encode(r) for r in test]
    from sklearn.feature_extraction import DictVectorizer
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import make_pipeline
    V = DictVectorizer()
    A = V.fit_transform(Xtrain).toarray()
    B = V.transform(Xtest).toarray()
    m = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=2000, random_state=42))
    m.fit(A, [r['label'] for r in train])
    return m.predict_proba(B)[:, 1]

def auth_report(test, probs, threshold=0.5):
    p = (probs >= threshold).astype(int)
    y = np.array([r['label'] for r in test])
    pair = collections.defaultdict(list)
    for i, r in enumerate(test):
        pair[r['pair']].append(i)
    complete = sum((len(ix) == 2 and all((p[j] == y[j] for j in ix)) for ix in pair.values()))
    return dict(n=len(test), accuracy=float(np.mean(p == y)), pair_correct=complete, pair_total=len(pair), false_positives=int(sum((p == 1) & (y == 0))), false_negatives=int(sum((p == 0) & (y == 1))))

def auth_single_channel_features(text):
    tokens = auth_words(text)
    f = {'neg': int(bool(auth_NEG.search(text))), 'pos': int(bool(auth_POS.search(text))), 'length': min(len(tokens), 200) / 200}
    for typ in ['url', 'email_address', 'number', 'calendar', 'currency']:
        f['num_' + typ] = min(5, sum((t == typ for _, _, t, v in auth_entities(text))))
    for term in ['before', 'after', 'without', 'not', 'only', 'production', 'staging', 'internal', 'external', 'personal', 'registered', 'unregistered', 'view-only', 'read-only', 'denied', 'revoked', 'pending', 'approved', 'authorized', 'verified', 'complete']:
        f['term_' + term] = int(term in text.lower())
    return f

def auth_read_dataset(path):
    d = json.loads(Path(path).read_text(encoding='utf-8'))
    g = collections.defaultdict(dict)
    for m in d['messages']:
        key = m['channel'].lower()
        cid = m['campaign_id']
        if key in g[cid]:
            raise ValueError('Duplicate channel for ' + cid)
        g[cid][key] = m
    rows = []
    for cid, p in sorted(g.items()):
        if set(p) != {'email', 'sms'}:
            raise ValueError('Missing Email/SMS ' + cid)
        e, s = (p['email'], p['sms'])
        if (e['label'], e['pair_id']) != (s['label'], s['pair_id']):
            raise ValueError('Inconsistent twin ' + cid)
        rows.append(dict(id=cid, pair=e['pair_id'], category=e['category'], email=e['text'], sms=s['text'], label=int(e['label']), context=bool(e.get('cross_channel_dependency', False))))
    return rows

def auth_evaluate_cv(rows, group_key, mode):
    from sklearn.model_selection import LeaveOneGroupOut
    groups = [r[group_key] for r in rows]
    oof = np.zeros(len(rows))
    for a, b in LeaveOneGroupOut().split(np.arange(len(rows)), [r['label'] for r in rows], groups):
        oof[b] = auth_build_predict([rows[i] for i in a], [rows[i] for i in b], mode)
    return oof

def auth_make_result(rows, prob):
    report_value = auth_report(rows, prob)
    report_value['predictions'] = [dict(campaign_id=r['id'], pair_id=r['pair'], category=r['category'], label=r['label'], predicted=int(z >= 0.5), probability_malicious=round(float(z), 6), correct=bool(int(z >= 0.5) == r['label']), selected_email_policy=auth_pick_policy(r['email'], r['sms']) if r['context'] else None) for r, z in zip(rows, prob)]
    return report_value

def auth_compute(dataset, historical, output):
    rows = auth_read_dataset(dataset)
    relevant = [r for r in rows if r['context']]
    if not relevant:
        raise ValueError('Dataset has no contextual pairs')
    assert len(relevant) % 2 == 0
    pair_counts = collections.Counter((r['pair'] for r in relevant))
    if any((x != 2 for x in pair_counts.values())):
        raise ValueError('Incomplete contextual pairs')
    for pid in pair_counts:
        sub = [r for r in relevant if r['pair'] == pid]
        if sub[0]['sms'] != sub[1]['sms']:
            raise ValueError('Contextual twins have differing SMS ' + pid)
        if {r['label'] for r in sub} != {0, 1}:
            raise ValueError('Contextual pair unbalanced ' + pid)
    result = {'study': 'Authorization-action evidence comparison; exploratory; labels pending independent semantic review', 'source': {'dataset_file': str(dataset), 'sha256': hashlib.sha256(Path(dataset).read_bytes()).hexdigest(), 'all_pairs': len({r['pair'] for r in rows}), 'contextual_pairs': len(pair_counts), 'campaigns': len(rows)}, 'method': {'features': 'Selected email policy clause, requested SMS action, token/negation/condition and exact ID/date/amount/reference comparisons. No pair IDs or labels are model features.', 'model': 'StandardScaler + LogisticRegression(C=0.1, random_state=42), decision threshold 0.5', 'warning': 'This candidate corpus and its expanded 55 pairs have already been inspected; do not characterize transfer as independent or sealed generalization.'}, 'evaluation': {}}
    for split in ['pair', 'category']:
        result['evaluation'][split] = {}
        for mode in ['email', 'sms', 'paired']:
            p = auth_evaluate_cv(relevant, split, mode)
            result['evaluation'][split][mode] = auth_make_result(relevant, p)
            m = result['evaluation'][split][mode]
            print(f"{split:8} {mode:7}: {m['accuracy']:.3f}, pairs {m['pair_correct']}/{m['pair_total']}, FP={m['false_positives']} FN={m['false_negatives']}", flush=True)
    if historical:
        old = auth_read_dataset(historical)
        oldids = {r['pair'] for r in old}
        train = [r for r in relevant if r['pair'] in oldids]
        test = [r for r in relevant if r['pair'] not in oldids]
        if not train or not test:
            raise ValueError('Historical dataset does not provide two non-empty training and new subsets')
        modern = {r['id']: r for r in rows}
        for r in old:
            if r['id'] not in modern:
                raise ValueError('Missing historical campaign ' + r['id'])
            n = modern[r['id']]
            if any((r[k] != n[k] for k in ['email', 'sms', 'label', 'pair'])):
                raise ValueError('Historical content mismatch: ' + r['id'])
        result['transfer'] = {'previous_contextual_pairs': len({r['pair'] for r in train}), 'expanded_contextual_pairs': len({r['pair'] for r in test}), 'historical_content_preserved': True, 'comparisons': {}}
        test_pair_order = list(dict.fromkeys((r['pair'] for r in test)))
        smap = {pid: next((r['sms'] for r in test if r['pair'] == test_pair_order[(i + 1) % len(test_pair_order)])) for i, pid in enumerate(test_pair_order)}
        broken = [dict(r, sms=smap[r['pair']]) for r in test]
        shifted_probas = auth_build_predict(train, broken, 'paired')
        result['transfer']['mismatched_sms_negative_control'] = {'warning': 'Invalid original labels after deliberately mismatching SMS; compare changes, NOT benchmark accuracy.', 'prediction_flip_count': int(sum(((a >= 0.5) != (b >= 0.5) for a, b in zip(shifted_probas, auth_build_predict(train, test, 'paired'))))), 'mean_absolute_probability_change': float(np.mean(np.abs(shifted_probas - auth_build_predict(train, test, 'paired'))))}
        for mode in ['email', 'sms', 'paired']:
            prob = auth_build_predict(train, test, mode)
            result['transfer']['comparisons'][mode] = auth_make_result(test, prob)
            m = result['transfer']['comparisons'][mode]
            print(f"TRANSFER {mode:7}: {m['accuracy']:.3f}, pairs {m['pair_correct']}/{m['pair_total']}, FP={m['false_positives']} FN={m['false_negatives']}", flush=True)
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    Path(output).write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding='utf-8')
    print('Saved', output)
    return result

# ===== Combined CLI =====
"""Unified Week 11 benchmark: TF-IDF+LR and Authorization->Action, 25/40/100 pairs.

Usage:
 py run_combined.py --dataset datasets/candidate_100_pairs.json --reference25 datasets/frozen_25_snapshot.json --reference40 datasets/candidate_40_snapshot.json --output results/results_100.json

Dependencies: numpy scikit-learn. Both models are retrained independently within identical LOPO/LOCO folds.
"""
import argparse, collections, datetime, hashlib, json, platform
from pathlib import Path
import numpy as np
import sklearn
from sklearn.model_selection import LeaveOneGroupOut

def summarize(rows, p, z, pairtypes):
    triples = [(r, int(p[i]), float(z[i])) for i, r in enumerate(rows)]
    groups = {'all': triples, 'contextual': [a for a in triples if pairtypes[a[0]['pair_id']] == 'contextual'], 'noncontextual': [a for a in triples if pairtypes[a[0]['pair_id']] != 'contextual']}
    for c in sorted({r['category'] for r in rows}):
        groups['category::' + c] = [a for a in triples if a[0]['category'] == c]
    return {k: base_metrics(v) for k, v in groups.items() if v}

def evaluate(dataset, refs):
    doc, rows, pairs, types = base_read(dataset)
    relational = auth_read_dataset(dataset)
    assert len(rows) == len(relational)
    byid = {r['id']: r for r in relational}
    if set(byid) != {r['campaign_id'] for r in rows}:
        raise ValueError('Model input campaign ID mismatch')
    rrows = [byid[r['campaign_id']] for r in rows]
    for r, q in zip(rows, rrows):
        if (r['pair_id'], r['category'], r['label'], r['email'], r['sms']) != (q['pair'], q['category'], q['label'], q['email'], q['sms']):
            raise ValueError('Model feature inputs differ for ' + r['campaign_id'])
    audits = {}
    for label, path in refs.items():
        if path:
            audits[label] = base_preservation(path, dataset)
            if not audits[label]['pass']:
                raise ValueError('Preservation audit FAILED: ' + str(audits[label]))
    result = {'study': 'Week 11 side-by-side baseline and authorization-action comparison', 'generated_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(), 'dataset': {'name': Path(dataset).name, 'sha256': base_digest(dataset), 'pairs': len(pairs), 'campaigns': len(rows), 'messages': len(doc['messages']), 'pair_types': dict(collections.Counter(types.values())), 'category_counts_pairs': dict(collections.Counter((r['category'] for r in rows if r['label'] == 0)))}, 'environment': {'python': platform.python_version(), 'numpy': np.__version__, 'sklearn': sklearn.__version__}, 'protocol': {'cross_validation': 'LOPO: leave one complete pair out; LOCO: leave one complete category out', 'models': {'tfidf_lr': 'TF-IDF word 1-2 grams, 5000 features + LogisticRegression(random_state=42, max_iter=1000)', 'authorization_action': 'Rule-derived *features*, learned via DictVectorizer + StandardScaler + LogisticRegression(C=0.1,max_iter=2000,random_state=42)'}, 'input_views': {'tfidf_email': 'Email', 'tfidf_sms': 'SMS', 'tfidf_fusion': 'Email and SMS concatenated', 'action_email': 'unary Email features', 'action_sms': 'unary SMS features', 'action_paired': 'explicit Email-policy vs SMS-action features'}, 'threshold': 0.5, 'no_abstentions': True, 'label_leakage': 'pair IDs, categories and labels used only for grouping/scoring, not model features', 'caveats': ['Review coverage varies by historical development stage; consult cumulative human-review documentation', 'Relational feature design was influenced by inspected corpus; results do not establish sealed out-of-sample generalization', 'SMS-only has mathematically zero correct whole pairs when SMS twins identical', 'Counterfactual pair accuracy is both twins classified correctly; not classification accuracy per campaign', 'Historical numbers from older scripts are not overwritten by new model/feature comparisons']}, 'preservation_audits': audits, 'results': {}}
    for split in ['LOPO', 'LOCO']:
        group = 'pair' if split == 'LOPO' else 'category'
        result['results'][split] = {}
        for name, typ, mode in [('tfidf_email', 'tfidf', 'email'), ('tfidf_sms', 'tfidf', 'sms'), ('tfidf_fusion', 'tfidf', 'fusion'), ('action_email', 'action', 'email'), ('action_sms', 'action', 'sms'), ('action_paired', 'action', 'paired')]:
            if typ == 'tfidf':
                p, z, folds = base_run(rows, split, mode)
            else:
                z = auth_evaluate_cv(rrows, group, mode)
                p = (z >= 0.5).astype(int)
                folds = []
            if len(p) != len(rows) or len(z) != len(rows):
                raise RuntimeError('Model incomplete')
            summary = summarize(rows, p, z, types)
            result['results'][split][name] = {'summary': summary, 'predictions': [{'campaign_id': r['campaign_id'], 'pair_id': r['pair_id'], 'category': r['category'], 'pair_type': types[r['pair_id']], 'label': r['label'], 'prediction': int(p[i]), 'probability_malicious': float(z[i]), 'correct': bool(int(p[i]) == r['label'])} for i, r in enumerate(rows)]}
            o = summary['all']
            ctx = summary.get('contextual', {})
            print(f"{split:4s} {name:13s} acc={o['accuracy']:.3f} FPR={o['benign_fpr']:.3f} contextual_pairs={ctx.get('correct_complete_pairs', 0)}/{ctx.get('complete_pairs', 0)}", flush=True)
    return result

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--reference25')
    parser.add_argument('--reference40')
    args = parser.parse_args()
    result = evaluate(args.dataset, {'25': args.reference25, '40': args.reference40})
    dest = Path(args.output)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print('SAVED', dest)
if __name__ == '__main__':
    main()
