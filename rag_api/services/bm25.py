"""BM25 scoring for the small candidate sets keyword search works on."""

import math

from rank_bm25 import BM25Okapi


class PositiveBM25(BM25Okapi):
    """BM25 with the IDF used by Lucene, which is never negative.

    The classic IDF turns negative for a term found in more than half of the
    corpus. Here the corpus is the set of chunks that already matched the query,
    so that is the normal case, and with three matches or fewer every score would
    come out negative.
    """

    def _calc_idf(self, nd: dict[str, int]) -> None:
        for word, freq in nd.items():
            self.idf[word] = math.log(
                1 + (self.corpus_size - freq + 0.5) / (freq + 0.5)
            )
