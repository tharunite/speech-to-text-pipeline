import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from stt import wer as w


def test_perfect_match():
    a = w.wer("the cat sat", "the cat sat")
    assert a.wer == 0.0 and a.hits == 3


def test_one_substitution():
    a = w.wer("the cat sat", "the cat sit")
    assert (a.substitutions, a.deletions, a.insertions) == (1, 0, 0)
    assert abs(a.wer - 1 / 3) < 1e-9


def test_deletion_and_insertion():
    a = w.wer("a b c d", "a c d")
    assert (a.substitutions, a.deletions, a.insertions) == (0, 1, 0)
    b = w.wer("a c d", "a x c d")
    assert (b.substitutions, b.deletions, b.insertions) == (0, 0, 1)


def test_normalisation_is_symmetric():
    assert w.wer("Mister Quilter's manner", "mr quilters manner").wer == 0.0
    assert w.wer("MISTER QUILTER IS", "Mr. Quilter is.").wer == 0.0


def test_empty_reference_is_zero():
    assert w.wer("", "hello").wer == 0.0


def test_corpus_wer_pools_counts():
    pairs = [("a b c d", "a b c d"), ("a b c d", "a b x d")]
    a = w.corpus_wer(pairs)
    assert a.ref_len == 8 and a.substitutions == 1
    assert abs(a.wer - 1 / 8) < 1e-9


def test_matches_jiwer_when_available():
    try:
        import jiwer
    except ImportError:
        return
    cases = [
        ("the quick brown fox jumps over the lazy dog", "the quick brown fox jump over lazy dog"),
        ("hello world this is a test", "hello word this is test"),
    ]
    for ref, hyp in cases:
        ours = w.align(w.normalize(ref), w.normalize(hyp)).wer
        theirs = jiwer.wer(" ".join(w.normalize(ref)), " ".join(w.normalize(hyp)))
        assert abs(ours - theirs) < 1e-9, (ours, theirs)
