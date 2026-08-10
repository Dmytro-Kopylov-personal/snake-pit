import sys, os
sys.path.insert(0, os.path.dirname(__file__))
from rag_metrics import mrr10, recall10, poison_rate, chunk_text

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
