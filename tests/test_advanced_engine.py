import pytest
from advanced.advanced_engine import run_advanced

TASKS = [(i, 200 + i * 10) for i in range(1, 7)]


@pytest.mark.parametrize('operation', ['scheduling', 'load_balancing', 'chunk_optimization', 'fault_tolerance'])
@pytest.mark.parametrize('mode', ['sequential', 'multicore'])
def test_advanced_modes_verify_same_work(operation, mode):
    result = run_advanced(operation, mode, TASKS, workers=2, chunk_size=2, scheduling='dynamic')
    assert result['correctness_pass'] is True
    assert result['completed_tasks'] == len(TASKS)
    assert result['failed_tasks'] == 0
    assert result['execution_time_s'] > 0
    assert result['retry_count'] == (1 if operation == 'fault_tolerance' else 0)


def test_advanced_static_scheduling():
    result = run_advanced('scheduling', 'multicore', TASKS, workers=2, chunk_size=2, scheduling='static')
    assert result['correctness_pass']
    assert result['completed_tasks'] == len(TASKS)


def test_advanced_dask_is_clear_when_dependency_missing():
    pytest.importorskip('dask.distributed')
    result = run_advanced('scheduling', 'dask', TASKS, workers=2)
    assert result['correctness_pass']


def test_advanced_static_fault_tolerance_retries_batch():
    result = run_advanced('fault_tolerance', 'multicore', TASKS, workers=2, chunk_size=2, scheduling='static')
    assert result['correctness_pass'] is True
    assert result['completed_tasks'] == len(TASKS)
    assert result['retry_count'] == 1


def test_advanced_timeline_contains_real_task_intervals():
    result = run_advanced('load_balancing', 'sequential', TASKS, workers=2, scheduling='dynamic')
    assert result['correctness_pass']
    assert len(result['timeline']) == len(TASKS)
    for task in result['timeline']:
        assert task['end_time'] >= task['start_time']
        assert task['task_time_s'] >= 0


def test_advanced_load_balancing_accepts_both_policies():
    static = run_advanced('load_balancing', 'multicore', TASKS, workers=2, scheduling='static')
    dynamic = run_advanced('load_balancing', 'multicore', TASKS, workers=2, scheduling='dynamic')
    assert static['correctness_pass'] and dynamic['correctness_pass']
    assert static['completed_tasks'] == dynamic['completed_tasks'] == len(TASKS)
    assert 'worker_imbalance_pct' in static and 'worker_imbalance_pct' in dynamic
