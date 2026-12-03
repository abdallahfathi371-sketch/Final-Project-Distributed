"""Parity checks for all twelve explicit graph backend modules."""
import math, pytest
GRAPH={'A':['B','C'],'B':['A','D','E'],'C':['A','F'],'D':['B'],'E':['B','F'],'F':['C','E']}
SOURCES=['A','B','C']; TARGET='F'

def _compare(a,b,algo):
    if algo=='pagerank':
        for node in a: assert math.isclose(a[node],b[node],abs_tol=1e-6)
    else: assert a==b

@pytest.mark.parametrize('algo', ['bfs','shortest_path','pagerank','degree_centrality'])
def test_sequential_and_multicore_modules(algo):
    seq=__import__(f'algorithms.sequential_{algo}',fromlist=['run']).run
    par=__import__(f'algorithms.parallel_{algo}',fromlist=['run']).run
    if algo=='bfs':
        a=seq(GRAPH,SOURCES); b=par(GRAPH,SOURCES,workers=2,chunk_size=2)
    elif algo=='shortest_path':
        a=seq(GRAPH,SOURCES,TARGET); b=par(GRAPH,SOURCES,TARGET,workers=2,chunk_size=2)
    else:
        a=seq(GRAPH); b=par(GRAPH,workers=2,chunk_size=2)
    _compare(a['result'],b['result'],algo)
    assert b['completed_tasks']>0

@pytest.mark.parametrize('algo', ['bfs','shortest_path','pagerank','degree_centrality'])
def test_dask_modules_match_sequential(algo):
    pytest.importorskip('dask.distributed')
    seq=__import__(f'algorithms.sequential_{algo}',fromlist=['run']).run
    dsk=__import__(f'algorithms.dask_{algo}',fromlist=['run']).run
    if algo=='bfs':
        a=seq(GRAPH,SOURCES); b=dsk(GRAPH,SOURCES,workers=2,chunk_size=2)
    elif algo=='shortest_path':
        a=seq(GRAPH,SOURCES,TARGET); b=dsk(GRAPH,SOURCES,TARGET,workers=2,chunk_size=2)
    else:
        a=seq(GRAPH); b=dsk(GRAPH,workers=2,chunk_size=2)
    _compare(a['result'],b['result'],algo)


def test_uneven_chunk_and_more_workers_than_chunks():
    from algorithms.parallel_degree_centrality import run
    result=run({'x':['y'],'y':['x'],'z':[]},workers=8,chunk_size=2)
    assert set(result['result'])=={'x','y','z'}
