import math, pytest
from algorithms.graph_engine import run_graph
from algorithms.sequential_portfolio_monte_carlo import run as seq_portfolio
from algorithms.parallel_portfolio_monte_carlo import run as multi_portfolio

UG={0:[1,2],1:[0,2,3],2:[0,1,3],3:[1,2],4:[]}

def test_graph_engine_backends_match():
    for algo in ['bfs','shortest_path','pagerank','degree_centrality']:
        kw={'sources':[0,1],'target':3,'chunk_size':2}
        s=run_graph(UG,algo,'sequential',**kw)
        for scheduling in ['static','dynamic']:
            m=run_graph(UG,algo,'multicore',workers=2,scheduling=scheduling,**kw)
            if algo=='pagerank':
                for k,v in s['result'].items(): assert math.isclose(v,m['result'][k],abs_tol=1e-6)
            else: assert s['result']==m['result']
            assert m['completed_tasks']>0

def test_graph_engine_pagerank_matches_networkx():
    import networkx as nx
    directed={'a':['b','c'],'b':['c'],'c':['a'],'d':['c']}
    actual=run_graph(directed,'pagerank','sequential',chunk_size=2)['result']
    g=nx.DiGraph(); g.add_nodes_from(directed); g.add_edges_from((u,v) for u,vs in directed.items() for v in vs)
    expected=nx.pagerank(g,alpha=.85,tol=1e-6,max_iter=100)
    for node in directed: assert math.isclose(actual[node],expected[node],abs_tol=1e-6)

def test_portfolio_mc_deterministic_across_sequential_and_multicore():
    a=seq_portfolio(12003,seed=19,chunk_size=1000)
    b=multi_portfolio(12003,workers=2,seed=19,chunk_size=1000)
    for k in ['average_return','probability_of_loss','var','worst_1pct_average_return']:
        assert math.isclose(a[k],b[k],rel_tol=0,abs_tol=1e-12)
    assert a['simulations']==12003

def test_portfolio_static_scheduling_matches_sequential():
    a=seq_portfolio(2503,seed=31,chunk_size=250)
    b=multi_portfolio(2503,workers=2,seed=31,chunk_size=250,scheduling='static')
    assert a['var']==b['var']
    assert a['worst_1pct_average_return']==b['worst_1pct_average_return']

def test_portfolio_mc_handles_uneven_chunks():
    r=seq_portfolio(1003,seed=2,chunk_size=100)
    assert r['simulations']==1003
    assert 0<=r['probability_of_loss']<=1
    assert r['var_confidence']==.95
    assert math.isclose(r['var_amount'],100000*r['var'])

def test_dask_portfolio_matches_when_available():
    pytest.importorskip('dask.distributed')
    from algorithms.dask_portfolio_monte_carlo import run
    a=seq_portfolio(1003,seed=7,chunk_size=100)
    b=run(1003,workers=2,seed=7,chunk_size=100)
    assert a['var']==b['var']


def test_graph_engine_bfs_and_degree_match_networkx():
    import networkx as nx
    g=nx.Graph(); g.add_nodes_from(UG); g.add_edges_from((u,v) for u,vs in UG.items() for v in vs)
    bfs=run_graph(UG,'bfs','sequential',sources=[0])['result'][0]['distances']
    expected=nx.single_source_shortest_path_length(g,0)
    for node in UG: assert bfs[node]==expected.get(node,math.inf)
    degree=run_graph(UG,'degree_centrality','sequential')['result']
    ref=nx.degree_centrality(g)
    for node in UG: assert math.isclose(degree[node],ref[node],abs_tol=1e-12)
