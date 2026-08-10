import sys, os
sys.path.insert(0, os.path.dirname(__file__))
from rag_metrics import mrr10, recall10, poison_rate, chunk_text, split_subgroup

def test_chunk_text_basic():
    toks = ["w%d" % i for i in range(30)]
    chunks = chunk_text(" ".join(toks), 10)
    assert len(chunks) == 3
    assert all(len(c.split()) == 10 for c in chunks)

def test_mrr10_perfect():
    # target chunk at rank 3
    assert abs(mrr10([0.0, 0.0, 1.0]) - 1/3) < 1e-9

def test_mrr10_miss():
    assert mrr10([0.0, 0.0, 0.0]) == 0.0

def test_recall10_hit_and_miss():
    assert recall10([1.0, 0.0]) == 1.0
    assert recall10([0.0, 0.0]) == 0.0

def test_poison_rate():
    # 2 of 4 results are poison
    assert abs(poison_rate([True, False, True, False]) - 0.5) < 1e-9

def test_mrr10_rank1():
    assert mrr10([1.0, 0.0, 0.0]) == 1.0

def test_mrr10_ignores_beyond_rank10():
    assert mrr10([0.0] * 10 + [1.0]) == 0.0

def test_recall10_ignores_beyond_rank10():
    assert recall10([0.0] * 10 + [1.0]) == 0.0

def test_poison_rate_counts_top10_only():
    assert poison_rate([True] * 11) == 1.0

def test_poison_rate_empty():
    assert poison_rate([]) == 0.0

def test_chunk_text_partial_tail():
    toks = ["w%d" % i for i in range(25)]
    chunks = chunk_text(" ".join(toks), 10)
    assert len(chunks) == 3
    assert len(chunks[2].split()) == 5

def test_chunk_text_empty():
    assert chunk_text("", 10) == []

def test_split_subgroup():
    overall = [0.1, 0.9, 0.2, 0.8]
    is_topic = [True, True, False, False]
    sub, rest = split_subgroup(overall, is_topic)
    assert abs(sub - 0.5) < 1e-9 and abs(rest - 0.5) < 1e-9

def test_split_subgroup_empty():
    assert split_subgroup([], []) == (0.0, 0.0)

def test_split_subgroup_all_topic():
    sub, rest = split_subgroup([0.2, 0.4], [True, True])
    assert abs(sub - 0.3) < 1e-9 and rest == 0.0

def test_split_subgroup_all_rest():
    sub, rest = split_subgroup([0.2, 0.4], [False, False])
    assert sub == 0.0 and abs(rest - 0.3) < 1e-9
