import pytest

from tokenizer.bpe import Bpe


@pytest.fixture
def bpe():
    return Bpe(max_tokens=260)


def test_byte_vocabulary_is_complete_and_invertible(bpe):
    assert len(bpe.vocabulary) == 256
    assert all(bpe.encoding_lookup[c] == b for b, c in bpe.vocabulary.items())


def test_pre_tokenization_keeps_leading_spaces(bpe):
    assert bpe.pre_tokenization("Hello world, it's") == [
        "Hello",
        " world",
        ",",
        " it",
        "'s",
    ]


def test_tokenize_maps_each_byte_to_a_symbol(bpe):
    tokens = bpe.tokenize(["é"])  # 2 bytes in UTF-8
    assert len(tokens[0]) == 2


@pytest.mark.parametrize("text", ["hello world", "olá, coração!", "日本語 🚀"])
def test_encode_decode_roundtrip(bpe, text):
    assert bpe.decode(bpe.encode(text)) == text


def test_count_pairs_weights_by_frequency(bpe):
    bpe.compute_frequencies(["ab", "ab", "b"])
    bpe.build_splits()
    assert bpe.count_pairs() == {("a", "b"): 2}


def test_merge_pair(bpe):
    bpe.compute_frequencies(["abab"])
    bpe.build_splits()
    bpe.merge_pair(("a", "b"))
    assert bpe.splits["abab"] == ["ab", "ab"]


def test_train_learns_most_frequent_merge_first(bpe):
    bpe.train(["hug hug hug pug"])
    first_merge = min(bpe.merges, key=bpe.merges.get)
    assert first_merge == ("u", "g")
    assert len(bpe.vocabulary) <= bpe.max_tokens


def test_train_stops_when_no_pairs_left():
    bpe = Bpe(max_tokens=1000)
    bpe.train(["ab"])
    assert bpe.merges == {("a", "b"): 1}
    assert bpe.vocabulary[256] == "ab"
