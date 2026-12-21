"""Check the numerical archive and compare the entire recalculated report."""
import hashlib
import math
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def compare(x, y, key='report'):
    if isinstance(x, dict) and isinstance(y, dict) and set(x) == set(y):
        for k in x:
            compare(x[k], y[k], key+'/'+k)
    elif isinstance(x, list) and isinstance(y, list) and len(x) == len(y):
        for i,(a,b) in enumerate(zip(x,y)):
            compare(a,b,key+'/'+str(i))
    elif isinstance(x,(int,float)) and isinstance(y,(int,float)) and math.isclose(x,y,abs_tol=1e-8,rel_tol=1e-9):
        return
    elif x != y:
        raise ValueError('Changed result at '+key)


def main():
    records = (ROOT/'SHA256SUMS').read_text(encoding='utf-8').splitlines()
    for record in records:
        digest, path = record.split('  ',1)
        if hashlib.sha256((ROOT/path).read_bytes()).hexdigest()!=digest:
            raise ValueError('Checksum mismatch for '+path)
    print('Verified',len(records),'files.')
    from replay import report
    expected=json.loads((ROOT/'reference_results.json').read_text(encoding='utf-8'))
    compare(expected,report())
    print('Verified',len(expected),'report entries.')


if __name__ == '__main__':
    main()
