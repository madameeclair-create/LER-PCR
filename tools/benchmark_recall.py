"""Report benchmark recall separately from joint success. Run from the source root."""
import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean
from protocol import ROOT, check, check_ids, cohort, read_protocol


def hits(score):
    check(isinstance(score['valid'], bool), 'Invalid pose validity field')
    if not score['valid']:
        return False
    error = float(score['rmse'])
    check(math.isfinite(error) and error >= 0, 'Invalid benchmark error')
    return error < 0.20


def read_logs(files, manifest, expected):
    rows = {}
    method = None
    for path in files:
        with path.open(encoding='utf-8-sig') as source:
            for line in source:
                if not line.strip():
                    continue
                r = json.loads(line)
                key = r['input']['id']
                check(key not in rows, f'Repeated input {key}')
                check(r['input'] == manifest.get(key), f'Input metadata mismatch at {key}')
                check(r.get('motion_scenario') is None and r.get('translation_distance_m') is None
                      and r.get('recovery_checkpoint', 'augmented') == 'augmented',
                      'Only the default motion and recovery checkpoint are supported')
                if method is None:
                    method = r['method']
                check(method in ('recovery', 'HybridReg') and method == r['method'], 'Unsupported or mixed methods')
                if method == 'recovery':
                    rows[key] = {'initial': hits(r['baseline']), 'final': hits(r['final'])}
                else:
                    check(manifest[key]['suite']=='HybridMatch', 'Expected HybridMatch only')
                    rows[key] = {'hybridreg': hits(r['final'])}
    check_ids(rows, expected)
    return rows


def archived(manifest, expected):
    output = {}
    with (ROOT/'reproduction'/'data'/'main.csv').open(encoding='utf-8-sig', newline='') as source:
        for r in csv.DictReader(source):
            key = int(r['id'])
            if key not in expected:
                continue
            check(key not in output, f'Duplicate input {key}')
            check(all(str(manifest[key][f]) == r[f] for f in ('suite','dataset','condition','scene')),
                  f'Manifest mismatch at {key}')
            names = ['initial','final']
            if r['suite'] == 'HybridMatch':
                names.append('hybridreg')
            output[key] = {}
            for name in names:
                val = r[name+'_rmse_m']
                output[key][name] = hits({'valid':bool(val), 'rmse':val})
    check_ids(output, expected)
    return output


def summarize(rows, manifest):
    buckets = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for key, row in rows.items():
        sample = manifest[key]
        if sample['suite']=='HybridMatch':
            label, scene = 'HybridMatch '+sample['condition'], 'pooled'
        else:
            if sample['suite']=='dynamic' and sample['condition']!='local_motion_25':
                continue
            label = sample['dataset'] + (' static' if sample['suite']=='static' else ' translated')
            scene = sample['scene']
        for name, value in row.items():
            buckets[label][name][scene].append(value)
    result = {}
    for key, methods in buckets.items():
        result[key] = {}
        for name, scores in methods.items():
            check(len(scores)==(1 if key.startswith('HybridMatch') else 8), 'Unexpected number of groups')
            result[key][name] = dict(count=sum(map(sum,scores.values())), n=sum(map(len,scores.values())),
                                     recall_percent=100*mean(mean(vals) for vals in scores.values()))
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cohort',choices=['indoor','hybrid','all'],default='all')
    p.add_argument('logs',type=Path,nargs='*',help='JSONL shards for one method. Omit to read the numerical archive.')
    a = p.parse_args()
    manifest, paired = read_protocol()
    expected = set(cohort(a.cohort,manifest,paired))
    rows = read_logs(a.logs,manifest,expected) if a.logs else archived(manifest,expected)
    print(json.dumps(summarize(rows,manifest), indent=2,sort_keys=True))


if __name__=='__main__':
    main()
