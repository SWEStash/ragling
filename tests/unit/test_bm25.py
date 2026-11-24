import pytest

from rag_api.services.bm25 import PositiveBM25

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("matches", [1, 2, 3, 50])
def test_every_match_scores_above_zero(matches):
    corpus = [["learn", "rate", f"w{i}"] for i in range(matches)]
    assert min(PositiveBM25(corpus).get_scores(["learn", "rate"])) > 0


def test_rare_terms_weigh_more_than_common_ones():
    corpus = [["model", "warmup"], ["model", "loss"], ["model", "data"]]
    scores = PositiveBM25(corpus).get_scores(["model", "warmup"])
    assert scores.argmax() == 0


def test_unrelated_text_scores_zero():
    assert PositiveBM25([["a"], ["b"]]).get_scores(["b"])[0] == 0
