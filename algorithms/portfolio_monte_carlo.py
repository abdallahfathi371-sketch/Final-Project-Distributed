"""Shared portfolio Monte Carlo helpers. Each chunk has a deterministic stream."""
import os, time
import numpy as np

ASSET_MEANS=np.array([0.08,0.05,0.03],dtype=float)
ASSET_VOLS=np.array([0.20,0.12,0.08],dtype=float)
CORRELATION=np.array([[1.0,.25,.15],[.25,1.0,.30],[.15,.30,1.0]],dtype=float)
COV=np.outer(ASSET_VOLS,ASSET_VOLS)*CORRELATION
WEIGHTS=np.array([.50,.30,.20],dtype=float)
INITIAL_VALUE=100000.0

def simulate_chunk(chunk_id, n_sims, seed, with_meta=False):
    """Simulate one chunk. Stream is tied to chunk ID, never to worker ID."""
    started=time.perf_counter(); wall_start=time.time()
    rng=np.random.default_rng(np.random.SeedSequence([int(seed),int(chunk_id)]))
    asset_returns=rng.multivariate_normal(ASSET_MEANS,COV,size=n_sims)
    portfolio_returns=asset_returns @ WEIGHTS
    if not with_meta: return portfolio_returns
    return {'returns':portfolio_returns,'task_id':int(chunk_id),'worker_id':f'pid:{os.getpid()}',
            'start_time':wall_start,'end_time':time.time(),'task_time':time.perf_counter()-started}

def summarize_returns(returns, confidence=.95, worst_fraction=.01):
    returns=np.asarray(returns,dtype=float)
    if returns.size==0: raise ValueError('At least one simulation is required')
    losses=-returns; var=float(np.quantile(losses,confidence))
    tail_n=max(1,int(np.ceil(returns.size*worst_fraction)))
    worst=np.partition(returns,tail_n-1)[:tail_n]
    return {'average_return':float(returns.mean()),
            'average_portfolio_value':float(INITIAL_VALUE*(1+returns.mean())),
            'probability_of_loss':float(np.mean(returns<0)),
            'var':var,'var_amount':float(INITIAL_VALUE*var),'var_confidence':confidence,
            'worst_1pct_average_return':float(worst.mean()),
            'worst_1pct_average_value':float(INITIAL_VALUE*(1+worst.mean())),
            'simulations':int(returns.size)}

def make_chunks(n_sims,chunk_size):
    if n_sims<1 or chunk_size<1: raise ValueError('n_sims and chunk_size must be positive')
    return [(i,min(chunk_size,n_sims-i*chunk_size)) for i in range((n_sims+chunk_size-1)//chunk_size)]
