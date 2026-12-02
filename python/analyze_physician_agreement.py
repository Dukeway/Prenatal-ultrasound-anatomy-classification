"""Audit paired physician annotations and calculate case-clustered agreement."""

import csv
from collections import Counter
import json
from pathlib import Path
import re

import numpy as np
import openpyxl

from run_ultrasound_rag_evaluation import ALLOWED_CATEGORIES, CERTAINTY_PRIORITY, normalize_prediction_json

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'outputs/analysis_inputs/appendix3.xlsx'
GOLD = ROOT / 'outputs/analysis_inputs/appendix1.xlsx'
OUT = ROOT / 'outputs/physician_agreement'
CATEGORIES = sorted(ALLOWED_CATEGORIES)
STATES = ['absent', 'present', 'suspected', 'uncertain']
SEED = 20261002
N_BOOTSTRAP = 10000


def table(ws):
    rows = list(ws.values)
    return [dict(zip(rows[0], row)) for row in rows[1:] if row and row[0] is not None]


def read_annotations(ws):
    cases = {}
    for row in table(ws):
        cid = row['case_id']
        assert cid not in cases, cid
        labels = {}
        for i in range(1, 6):
            cat, cert = row[f'category{i}'], row[f'certaint{i}']
            if cat is None and cert is None:
                continue
            assert cat in CATEGORIES and cert in CERTAINTY_PRIORITY, (cid, cat, cert)
            if cat not in labels or CERTAINTY_PRIORITY[cert] > CERTAINTY_PRIORITY[labels[cat]]:
                labels[cat] = cert
        assert labels, cid
        if 'category_certainty_pairs' in row:
            provided = {v.strip() for v in row['category_certainty_pairs'].split(';') if v.strip()}
            assert provided == {f'{cat}|{cert}' for cat, cert in labels.items()}, cid
        cases[cid] = {'raw_text': row['raw_text'], 'labels': labels}
    return cases


def array(cases, ids):
    return np.array([[STATES.index(cases[c]['labels'].get(cat, 'absent')) for cat in CATEGORIES] for c in ids])


def per_case(a, b):
    matrices = np.zeros((len(a), 4, 4), dtype=np.int64)
    for i in range(len(a)):
        np.add.at(matrices[i], (a[i], b[i]), 1)
    binary = np.zeros((len(a), 2, 2), dtype=np.int64)
    for i in range(len(a)):
        np.add.at(binary[i], ((a[i] > 0).astype(int), (b[i] > 0).astype(int)), 1)
    joint_tp = ((a == b) & (a > 0)).sum(axis=1)
    cat_tp = ((a > 0) & (b > 0)).sum(axis=1)
    return matrices, binary, np.column_stack([
        (a == b).all(axis=1), ((a > 0) == (b > 0)).all(axis=1),
        joint_tp, (a > 0).sum(axis=1)-joint_tp, (b > 0).sum(axis=1)-joint_tp,
        cat_tp, (a > 0).sum(axis=1)-cat_tp, (b > 0).sum(axis=1)-cat_tp])


def kappa(m):
    n = m.sum(axis=(-1, -2))
    po = np.trace(m, axis1=-2, axis2=-1)/n
    pe = (m.sum(axis=-1)*m.sum(axis=-2)).sum(axis=-1)/(n*n)
    return np.divide(po-pe, 1-pe, out=np.full_like(po, np.nan, dtype=float), where=(1-pe) > 0)


def independent_kappa(a, b):
    left, right = Counter(a.tolist()), Counter(b.tolist())
    n = len(a)
    observed = sum(x == y for x, y in zip(a, b))
    expected_numerator = sum(left[x]*right[x] for x in set(left)|set(right))
    return (n*observed-expected_numerator)/(n*n-expected_numerator)


def metrics(m4, m2, counts, n):
    return {'category_set_agreement': counts[..., 1]/n,
            'joint_set_agreement': counts[..., 0]/n,
            'category_presence_kappa': kappa(m2), 'four_state_kappa': kappa(m4),
            'micro_category_f1': 2*counts[..., 5]/(2*counts[..., 5]+counts[..., 6]+counts[..., 7]),
            'micro_joint_f1': 2*counts[..., 2]/(2*counts[..., 2]+counts[..., 3]+counts[..., 4]),
            'micro_joint_precision': counts[..., 2]/(counts[..., 2]+counts[..., 3]),
            'micro_joint_recall': counts[..., 2]/(counts[..., 2]+counts[..., 4])}


def write_csv(name, rows):
    with (OUT/name).open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    w = openpyxl.load_workbook(SOURCE, read_only=True, data_only=True)
    data = {s: read_annotations(w[s]) for s in ['Doctor1', 'Doctor2', 'Gold Standard']}
    ids = sorted(data['Doctor1'])
    assert len(ids) == 504
    for d in data.values():
        assert set(d) == set(ids)
        assert all(d[c]['raw_text'] == data['Doctor1'][c]['raw_text'] for c in ids)
    supplied_gold = openpyxl.load_workbook(GOLD, read_only=True, data_only=True)
    reference = {}
    for sheet in ['Internal annotations', 'External annotations']:
        for row in table(supplied_gold[sheet]):
            _, cats, pairs, err = normalize_prediction_json(json.loads(row['annotation_json']))
            assert not err
            reference[row['case_id']] = {'labels': dict(p.split('|') for p in pairs), 'raw_text': row['raw_text']}
    assert set(reference) == set(ids)
    gold_mismatch = [c for c in ids if reference[c]['labels'] != data['Gold Standard'][c]['labels']]
    text_mismatch = [c for c in ids if reference[c]['raw_text'] != data['Gold Standard'][c]['raw_text']]
    substantive_text_mismatch = [c for c in text_mismatch if re.sub(r'\s+', '', reference[c]['raw_text']) != re.sub(r'\s+', '', data['Gold Standard'][c]['raw_text'])]
    assert not gold_mismatch and not substantive_text_mismatch
    matrices = {s: array(d, ids) for s, d in data.items()}
    rng = np.random.default_rng(SEED)
    comparisons = [('Doctor1', 'Doctor2'), ('Doctor1', 'Gold Standard'), ('Doctor2', 'Gold Standard')]
    result, cases, by_category = [], [], []
    details = {}
    for first, second in comparisons:
        name = first+' vs '+second
        a, b = matrices[first], matrices[second]
        m4, m2, counts = per_case(a, b)
        for cohort in ['All', 'Internal', 'External']:
            idx = np.array([i for i,c in enumerate(ids) if cohort == 'All' or c.startswith(cohort+'_')])
            n = len(idx)
            point = metrics(m4[idx].sum(0), m2[idx].sum(0), counts[idx].sum(0), n)
            assert np.isclose(point['four_state_kappa'], independent_kappa(a[idx].ravel(), b[idx].ravel()))
            assert np.isclose(point['category_presence_kappa'], independent_kappa((a[idx] > 0).ravel(), (b[idx] > 0).ravel()))
            weights = np.zeros((N_BOOTSTRAP, len(ids)), dtype=np.int64)
            for hospital in ['Internal', 'External']:
                group = np.array([i for i in idx if ids[i].startswith(hospital+'_')])
                if len(group):
                    weights[:,group] = rng.multinomial(len(group), np.full(len(group), 1/len(group)), size=N_BOOTSTRAP)
            estimates = metrics((weights @ m4.reshape(len(ids),16)).reshape(-1,4,4),
                                (weights @ m2.reshape(len(ids),4)).reshape(-1,2,2), weights @ counts, n)
            row = {'comparison': name, 'cohort': cohort, 'n_cases': n, 'n_case_category_units': n*12,
                   'joint_exact_cases': int(counts[idx,0].sum()), 'category_exact_cases': int(counts[idx,1].sum())}
            for metric, value in point.items():
                lo, hi = np.nanquantile(estimates[metric], [0.025, 0.975])
                row.update({metric: float(value), metric+'_ci_low': float(lo), metric+'_ci_high': float(hi)})
            result.append(row)
            for col, cat in enumerate(CATEGORIES):
                c4, c2, _ = per_case(a[idx,col:col+1], b[idx,col:col+1])
                by_category.append({'comparison': name, 'cohort': cohort, 'category': cat, 'n_cases': n,
                                    'first_rater_positive_cases': int((a[idx,col] > 0).sum()),
                                    'second_rater_positive_cases': int((b[idx,col] > 0).sum()),
                                    'four_state_observed_agreement': float((a[idx,col] == b[idx,col]).mean()),
                                    'category_presence_kappa': float(kappa(c2.sum(0))), 'four_state_kappa': float(kappa(c4.sum(0)))})
        details[name] = {'four_state_matrix': m4.sum(0).tolist(), 'category_presence_matrix': m2.sum(0).tolist()}
    a, b, g = matrices['Doctor1'], matrices['Doctor2'], matrices['Gold Standard']
    for i,c in enumerate(ids):
        category_equal = bool(np.array_equal(a[i]>0, b[i]>0))
        joint_equal = bool(np.array_equal(a[i], b[i]))
        cases.append({'case_id': c, 'cohort': c.split('_')[0],
                      'category_set_agreement': category_equal, 'joint_set_agreement': joint_equal,
                      'disagreement_type': 'None' if joint_equal else 'Certainty only' if category_equal else 'Anatomical category',
                      'doctor1_vs_gold_category_exact': bool(np.array_equal(a[i]>0,g[i]>0)),
                      'doctor2_vs_gold_category_exact': bool(np.array_equal(b[i]>0,g[i]>0)),
                      'doctor1_vs_gold_joint_exact': bool(np.array_equal(a[i],g[i])),
                      'doctor2_vs_gold_joint_exact': bool(np.array_equal(b[i],g[i])),
                      'doctor1_pairs': '; '.join(f'{cat}|{cert}' for cat,cert in sorted(data['Doctor1'][c]['labels'].items())),
                      'doctor2_pairs': '; '.join(f'{cat}|{cert}' for cat,cert in sorted(data['Doctor2'][c]['labels'].items())),
                      'gold_pairs': '; '.join(f'{cat}|{cert}' for cat,cert in sorted(data['Gold Standard'][c]['labels'].items()))})
    w.close()
    supplied_gold.close()
    write_csv('agreement_summary.csv', result)
    write_csv('case_level_agreement.csv', cases)
    write_csv('category_level_agreement.csv', by_category)
    (OUT / 'confusion_matrices.json').write_text(json.dumps(details, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
