#!/usr/bin/env python3
"""Conditional sign randomization for a fixed candidate. NumPy and SciPy.
Use half phases computed BEFORE wrapping, with each photon's weight.
Assumes independent fair cycle parities, conditional on doubled phases and weights.
The result is conditional on a fixed model. It is not blind-search calibration."""
import argparse
import hashlib
import json
import tempfile
from pathlib import Path

import numpy as np
from scipy.stats import chi2,binomtest

def odd_basis(phase,w):
    h=np.asarray(phase,dtype=float)
    w=np.asarray(w,dtype=float)
    if h.ndim!=1 or h.shape!=w.shape or len(h)==0 or not (np.isfinite(h).all() and np.isfinite(w).all()) or np.any(w<0) or not np.any(w>0):
        raise ValueError('Supply finite phase and nonnegative weight arrays with positive total weight')
    a=2*np.pi*h[:,None]*np.array([1.,3.,5.])
    x=w[:,None]*np.hstack((np.cos(a),np.sin(a)))
    u,s,v=np.linalg.svd(x,full_matrices=False)
    return u[:,s>np.max(x.shape)*np.finfo(float).eps*s[0]]

def sign_statistics(u,draws,seed,chunk=4096):
    """Sample fair signs. Each byte encodes the signs of eight successive events."""
    rng=np.random.default_rng(seed)
    rank=u.shape[1]
    padded=np.pad(u,((0,(-len(u))%8),(0,0)))
    blocks=padded.reshape(-1,8,rank)
    signs=2.*np.unpackbits(np.arange(256,dtype=np.uint8)[:,None],axis=1)-1.
    sums=signs@blocks
    ix=np.arange(len(blocks))
    out=np.empty(draws)
    for j in range(0,draws,chunk):
        size=min(chunk,draws-j)
        code=rng.integers(256,size=(size,len(blocks)),dtype=np.uint8)
        v=sums[ix,code].sum(axis=1)
        out[j:j+size]=np.einsum('ij,ij->i',v,v)
    return out

def odd_probability(phases_half, weights, *, draws=131072,seed=4171):
    """Reference fixed-sample statistic and add-one randomization tail with MC interval."""
    u=odd_basis(phases_half,weights)
    r=u.shape[1]
    t=float(np.sum(u.sum(0)**2))
    leverage=np.sum(u*u,axis=1)
    result=dict(n=len(u),rank=r,T2=t,chi2_asymptotic_p=float(chi2.sf(t,r)),
                conditional_variance=float(2*r-2*(leverage@leverage)),max_leverage=float(leverage.max()))
    if draws:
        vals=sign_statistics(u,draws,seed)
        ge=int((vals>=t-1e-10).sum())
        ci=binomtest(ge,draws).proportion_ci()
        result.update(seed=seed,draws=draws,ge_observed=ge,sign_mc_p=(ge+1)/(draws+1),
                      tail_CI_low=ci.low,tail_CI_high=ci.high,ge_nominal_001=int((vals>=chi2.isf(.001,r)).sum()),
                      ge_nominal_0001=int((vals>=chi2.isf(.0001,r)).sum()))
    return result


def main():
    repo = Path(__file__).resolve().parents[1]
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--result',type=Path,default=repo/'results/paired_calibration_benchmark.json',
                    help='Suite JSON, or one saved held-out winner with --photons')
    ap.add_argument('--case-id',default='E3_prosp_2pk_nearsym_048')
    ap.add_argument('--photons',type=Path,help='Exact 2,000-photon input. If absent, regenerate the injection.')
    ap.add_argument('--draws',type=int,default=65536,help='Random sign samples per split, or 0 for asymptotic only')
    ap.add_argument('--seed',type=int,default=202612280)
    a=ap.parse_args()
    if a.draws<0 or a.seed<0:
        ap.error('draws and seed must be nonnegative')
    data=json.loads(a.result.read_text())
    if 'cases' in data:
        if not data['config'].get('heldout'):
            ap.error('A held-out search is required')
        rows=[x for x in data['cases'] if x['case_id']==a.case_id]
        if len(rows)!=1:
            ap.error('Supply a unique case ID')
        r=rows[0]
    else:
        r=data
        if not a.photons or not r.get('heldout') or r.get('hstat_n')!=1000 or r.get('pool_n')!=120:
            ap.error('A standalone result needs --photons and a held-out 1000/120 search')
    if not r.get('locked_on') or np.shape(r.get('p_f72'))!=(5,3):
        ap.error('A locked solution with five f72 triplets is required')
    import benchmark_pulsar_injection as bpi
    with tempfile.TemporaryDirectory() as d:
        src=a.photons
        if src is None:
            import benchmark_paired_calibration as gen
            bg=repo/'results/bench_backgrounds'/(r['bg_tag']+'_bary.bin')
            if hashlib.sha256(bg.read_bytes()).hexdigest()!=r['bg_sha256']:
                ap.error('Background hash differs')
            src=Path(d)/'synthetic.bin'
            if 'realization_seed' in r:
                gen.inject_case(bg,r,src)
            else:
                bpi.inject_pulsar(bg,r,src)
        n,_,_,_,w,_,S,sha=bpi.load_bary_bin(src)
    if n!=2000 or (r.get('injected_sha256') and sha!=r['injected_sha256']):
        ap.error('Input size or hash mismatch')
    order=np.argsort(-w,kind='stable')
    top=np.sort(order[:1000])
    sub=np.asarray(r['best_subset'])
    if (sub.shape!=(80,) or sub.dtype.kind not in 'iu' or len(np.unique(sub))!=80 or
            sub.min()<0 or sub.max()>=1000 or not np.isin(top[sub],order[:120]).all()):
        ap.error('Invalid subset')
    use=np.delete(top,sub)
    p=bpi.eval_phases_decimal(r['p_vec'],S,p_f72=r['p_f72'],divisor=2)
    stored=r.get('cpu_best_H',r.get('gpu_best_H',r.get('best_H')))
    H=bpi.eval_h5((2*p[use])%1,w[use])[0]
    if stored is None or abs(H-stored)>1e-3:
        ap.error('Stored winner score does not match this input and subset')
    ans={'case':r.get('case_id','single'),'sha256':sha,'input_hash_verified':bool(r.get('injected_sha256')),
         'H5_check':H,'reported_hz':r['p_vec'][1],'half_hz':r['p_vec'][1]/2,
         'interpretation':'Fixed-candidate diagnostic only. The pooled result uses the lower ranks. No search-wide correction.',
         'regions':{}}
    for j,(name,ids) in enumerate([('scoring920',use),('lower1000',order[1000:]),('pooled1920',np.r_[use,order[1000:]])]):
        ans['regions'][name]=odd_probability(p[ids],w[ids],draws=a.draws,seed=a.seed+j)
    print(json.dumps(ans,indent=2,allow_nan=False))
if __name__=='__main__':
    main()
