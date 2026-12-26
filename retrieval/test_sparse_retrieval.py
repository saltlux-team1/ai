import numpy as np
import pytest
from scipy.sparse import csr_matrix

from retrieval.compare_sparse import paired_difference
from retrieval.sparse_retrieval import rrf, top_sparse


def test_sparse_dot_product_uses_all_shared_terms_and_breaks_ties():
    postings = csr_matrix([[1, 3, 0, 1], [2, 0, 0, 2]], dtype=np.float32)
    query = csr_matrix([[2, 2]], dtype=np.float32)
    chunk_ids = ["z", "b", "unmatched", "a"]
    assert top_sparse(query, postings, chunk_ids, 4) == [
        ("a", 6.0),
        ("b", 6.0),
        ("z", 6.0),
    ]
    assert top_sparse(query, postings, chunk_ids, 2) == [("a", 6.0), ("b", 6.0)]


def test_rrf_uses_one_based_ranks_and_limits_each_input():
    rankings = (["z", "shared", "excluded"], ["b", "shared", "excluded"])
    assert rrf(rankings, k=60, depth=2) == [("shared", 2 / 62), ("b", 1 / 61)]


def test_paired_difference_keeps_the_question_pairing():
    baseline = np.array([0.40, 0.45, 0.50, 0.55, 0.60])
    deltas = np.array([0.03, 0.04, 0.05, 0.06, 0.07])
    comparison = paired_difference(baseline + deltas, baseline, 0.95)
    assert comparison["difference"] == pytest.approx(0.05)
    assert comparison["interval"] == pytest.approx([0.030368, 0.069632], abs=1e-6)
    assert comparison["p"] == pytest.approx(0.00211065, abs=1e-8)
