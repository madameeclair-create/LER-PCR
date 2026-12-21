"""Recompute the LER-PCR tables from archived numerical observations on a CPU."""
from pathlib import Path
import csv, collections, json
import numpy as np

BASE = Path(__file__).resolve().parent
DSETS = ['3DMatch','3DLoMatch']
CONDS = ['baseline','drop_region_25','local_motion_25']

def read(name):
    with (BASE/'data'/(name+'.csv')).open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))

def index(name):
    rows = read(name)
    result = {int(a['id']):a for a in rows}
    if len(result) != len(rows):
        raise ValueError('Duplicate ID in '+name)
    return result

def num(x):
    return float(x) if x!='' else float('inf')

def ok(a,p='initial',angle=5.,distance=.2):
    return int(num(a[p+'_rre_deg']) < angle and num(a[p+'_rte_m']) < distance)

def rr(a,p):
    return int(num(a[p+'_rmse_m']) < .2)

def groups(rows,key):
    g=collections.defaultdict(list)
    for r in rows:
        g[key(r)].append(r)
    return g

def rates(rows,metric=ok):
    g=groups(rows,lambda r:r['scene'])
    assert len(g)==8
    return np.array([[np.mean([metric(a,p) for a in g[s]]) for p in ['initial','final']] for s in sorted(g)])*100.

def counts(pairs):
    v=np.array(pairs,dtype=int)
    return [int(v[:,0].sum()), int(v[:,1].sum()),int(sum(v[:,0]<v[:,1])),int(sum(v[:,0]>v[:,1]))]

def replay(initial,options,remove='',raw=False,threshold=.18,margin=.01):
    """Iterate over the recorded distinct candidates. Eligibility never reads test errors."""
    def valid(p):
        return ((remove=='trigger' or float(p['heldout_baseline'])<=threshold)
            and (remove=='change' or (float(p['rotation_change_deg'])<=15 and float(p['translation_change_m'])>=.2))
            and (remove=='recurrence' or int(p['agreement'])>=2)
            and (remove=='cells' or int(p['witnesses'])>=2))
    key='full_margin' if raw else 'margin'
    picks={}
    for k in initial:
        best=max((p for p in options.get(k,[]) if valid(p)), key=lambda p:float(p[key]),default=None)
        if best is not None and (remove=='margin' or float(best[key])>margin):
            picks[k]=best
    return {k:ok(picks[k],'trial') if k in picks else ok(a) for k,a in initial.items()},picks

def report():
    M=index('main')
    A=index('comparisons')
    B=index('bank_baselines')
    side=index('sides')
    assert len(M)==25035 and len(A)==384 and set(A)==set(B)==set(side)
    assert all(M[i]['seed']=='11' for i in A)
    R={}
    dyn=[v for v in M.values() if v['suite']=='dynamic']
    assert len(dyn)==18030
    for ds in DSETS:
        rows=[r for r in dyn if r['dataset']==ds]
        for c in CONDS:
            L=[r for r in rows if r['condition']==c]
            mm=rates(L)
            delta=mm[:,1]-mm[:,0]
            idx=np.random.default_rng(261126).integers(0,8,(10000,8))
            ci=np.quantile(delta[idx].mean(axis=1),[.025,.975])
            R['T1 '+ds+' '+c]=[len(L),*map(float,mm.mean(axis=0)),float(delta.mean()),*map(float,ci),*counts([(ok(a),ok(a,'final')) for a in L])[2:]]
        L=[r for r in rows if r['condition']==CONDS[2]]
        R['Translated RR '+ds]=rates(L,rr).mean(axis=0).tolist()
        R['LOSO range '+ds]=[float((delta.sum()-fn(delta))/7) for fn in (max,min)]
        R['Seed gains '+ds]=[float(np.diff(rates([r for r in L if r['seed']==str(seed)]).mean(axis=0))[0]) for seed in (11,29)]
        for good in (True,False):
            failures=[r for r in L if not ok(r) and (num(r['initial_rre_deg'])<5)==good]
            n=sum(ok(a,'final') for a in failures)
            R['S5 '+ds+(' rotation within' if good else ' rotation outside')]=[len(failures),n,100*n/len(failures)]
        paired=groups(rows,lambda r:(r['parent'],r['input_seed']))
        mat=collections.Counter()
        for v in paired.values():
            f={a['condition']:ok(a) for a in v}
            assert len(f)==len(v)==3
            mat[f[CONDS[1]],f[CONDS[2]]]+=1
        R['S1 '+ds]=[mat[t] for t in [(1,1),(1,0),(0,1),(0,0)]]
        v=[a for a in M.values() if a['suite']=='static' and a['dataset']==ds]
        R['T4 '+ds]=rates(v,rr).mean(axis=0).tolist()
        R['T4 counts '+ds]=counts([(rr(a,'initial'),rr(a,'final')) for a in v])
        R['Searches '+ds]=[sum(int(a['passes'])>0 for a in L),sum(int(a['passes'])>0 and not ok(a) for a in L),sum(int(a['covered']) and not ok(a) for a in L)]
    for c in ['animated','rigid_control']:
        v=[a for a in M.values() if a['condition']==c]
        assert len(v)==2000
        R['T4 '+c]=[100*sum(rr(a,p) for a in v)/len(v) for p in ['initial','final','hybridreg']]
    for name in ('initial','SC2PCR','TEASER','MAC_linux','MAC_basic','GeoTransformer','tuned','LER-PCR'):
        preds={k:ok(M[k],'initial' if name=='tuned' else 'final') if name in ('tuned','LER-PCR') else ok(a,name) for k,a in A.items()}
        R['T2 '+name]=[sum(preds[k] for k in A if M[k]['condition']==c) for c in CONDS]+[sum(preds.values())]
    opts=groups(read('candidates'),lambda r:int(r['id']))
    assert len(opts)==188 and sum(map(len,opts.values()))==469
    all_ids=list(B)
    def stats(final,picks):
        ci=counts([(ok(B[k]),final[k]) for k in all_ids])
        return [ci[1],ci[1]-ci[0],sum(final[k] for k in B if M[k]['condition']==CONDS[2]),len(picks),*ci[2:]]
    for key,raw in [('',False),('trigger',False),('change',False),('recurrence',False),('cells',False),('margin',False),('',True),('recurrence',True)]:
        final,picks=replay(B,opts,key,raw)
        R['T3 '+('raw ' if raw else 'trimmed ')+('omit '+key if key else 'all')]=stats(final,picks)
    full,_=replay(B,opts)
    R['Run differences']={str(k):[ok(M[k],'final'),full[k],int(side[k]['spatial-18-6'])] for k in B if len({ok(M[k],'final'),full[k],int(side[k]['spatial-18-6'])})>1}
    for n in ('source-only','reference-only','spatial-18-6'):
        R['Sides '+n]=counts([(int(v['initial']),int(v[n])) for v in side.values()])
    R['Support sensitivity']=[sum(replay(B,opts,threshold=t)[0].values()) for t in (.12,.15,.18,.21,.24)]
    R['Margin sensitivity']=[stats(*replay(B,opts,margin=t)) for t in (0.,.005,.01,.015,.02)]
    for n,g in groups(read('masks'),lambda a:a['variant']).items():
        R['S2 '+n]=[sum(int(r[v]) for r in g) for v in ('passes','coverage','success')]
    centers=groups(read('centers'),lambda a:int(a['id']))
    changes=collections.defaultdict(list)
    for k,r in centers.items():
        d={x['variant']:float(x['moving_coverage']) for x in r}
        changes[M[k]['scene']].append(100*(d['spatial-18-6']-d['core-18-6']))
    gain=np.array([changes[s] for s in sorted(changes)])
    samples=np.random.default_rng(261125).integers(0,len(gain),(10000,len(gain)))
    R['Center coverage gain']=[float(np.median(gain)),*np.quantile(np.median(gain[samples].reshape(10000,-1),axis=1),[.025,.975]).tolist()]
    for name in ['motion','motion_external']:
        for k,g in groups(read(name),lambda r:(r['condition'],M[int(r['id'])]['dataset'],r.get('method','tuned'))).items():
            assert len(g)==64
            R['S3/S4 '+' '.join(k)]=[sum(ok(r,p) for r in g) for p in (['initial','final'] if name=='motion' else ['final'])]
    x=np.array([[float(a['native_s']),float(a['extra_s']),int(a['passes'])] for a in dyn])
    R['Latency medians and P95 ms']=(np.quantile(1000*np.c_[x[:,0],x[:,0]+x[:,1]],[.5,.95],axis=0)).tolist()
    R['Triggered cases']=int(sum(x[:,2]>0))
    R['T3 initial'] = stats({k:ok(v) for k,v in B.items()}, {})
    R['S6 rows'] = {}
    for run, x, y in [('Table 2',{k:ok(M[k]) for k in B},{k:ok(M[k],'final') for k in B}),
                       ('Table 3',{k:ok(v) for k,v in B.items()},full),
                       ('Sides',{k:int(v['initial']) for k,v in side.items()},{k:int(v['spatial-18-6']) for k,v in side.items()})]:
        R['S6 rows'][run]=[sum(t.values()) for t in (x,y)]+[sum(t[k] for k in B if M[k]['condition']==CONDS[2]) for t in (x,y)]
    R['Released erasure'] = counts([(ok(r),ok(r,'final')) for r in read('released')])
    R['Training summaries'] = read('training_summary')
    R['Competing pose summaries'] = json.loads((BASE/'data'/'competing_pose_summary.json').read_text(encoding='utf-8-sig'))
    eligible=lambda p:(float(p['heldout_baseline'])<=.18 and float(p['rotation_change_deg'])<=15 and float(p['translation_change_m'])>=.2 and int(p['agreement'])>=2)
    failure_paths=collections.Counter()
    for k,v in opts.items():
        if ok(B[k]) or not any(ok(r,'trial') for r in v): continue
        assert len({r['heldout_baseline'] for r in v})==1
        if full[k]:label='recovered'
        elif float(v[0]['heldout_baseline'])>.18:label='untriggered'
        elif not any(eligible(r) and int(r['witnesses'])>=2 for r in v):label='ineligible'
        else:label='margin or ranking'
        failure_paths[label]+=1
    R['T3 recoverable paths']=dict(failure_paths)
    eligible_trials=[p for trials in opts.values() for p in trials if eligible(p)]
    R['Eligible before two cells, excluded, excluded above cutoff']=[len(eligible_trials),sum(int(p['witnesses'])<2 for p in eligible_trials),sum(int(p['witnesses'])<2 and float(p['margin'])>.01 for p in eligible_trials)]
    R['Extra passes by suite']={k:float(np.mean([int(r['passes']) for r in g])) for k,g in groups(list(M.values()),lambda r:r['suite']).items()}
    for ds in DSETS:
        v=[r for r in dyn if r['dataset']==ds and r['condition']==CONDS[2]]
        swaps=[r for r in v if int(r['replaced'])]
        dt=np.array([float(r['initial_rte_m'])-float(r['final_rte_m']) for r in swaps])
        da=np.array([float(r['initial_rre_deg'])-float(r['final_rre_deg']) for r in swaps])
        R['Replacements '+ds]=[len(swaps),int(sum(dt>0)),float(np.median(dt)),float(np.median(da))]+[float(np.mean([float(r[t+'_rte_m']) for r in swaps])) for t in ('initial','final')]
        R['Saved passes percent '+ds]=100*(1-sum(int(r['passes']) for r in v)/(6*len(v)))
    for name,g in groups(read('centers'),lambda r:r['variant']).items():
        R['Centers '+name]=[float(np.median([float(v[key]) for v in g])) for key in ['moving_coverage','best_single']]+[sum(int(v[key]) for v in g) for key in ['passes','coverage','success']]
    R['Center coverage improvements']=int((gain>0).sum())
    return R

if __name__=='__main__':
    print(json.dumps(report(),indent=2,ensure_ascii=False))
