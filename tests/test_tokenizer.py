import pytest

from apna_gpt.tokenizer import BPETokenizer, StreamDecoder

CORPUS = "the cat sat on the mat. the cat ate. नमस्ते दुनिया. કેમ છો? 🙂 " * 20
EOT = "<|endoftext|>"


def tok():
    return BPETokenizer.train(CORPUS, vocab_size=300, special_tokens=[EOT])


def test_vocab_size_exact():
    assert tok().vocab_size == 300


def test_special_token_gets_last_id():
    assert tok().special_ids[EOT] == 299


@pytest.mark.parametrize("s", ["", "hello", "नमस्ते", "કેમ છો?", "🙂🙂", "\n\t  x", "never seen 字"])
def test_roundtrip(s):
    t = tok()
    assert t.decode(t.encode(s)) == s


def test_training_is_deterministic():
    assert tok().encode(CORPUS) == tok().encode(CORPUS)


def test_ties_pick_the_smallest_pair():
    # "ab" and "xy" both appear once: (a, b) is the smaller pair, so it is merged first.
    t = BPETokenizer.train("xy ab", vocab_size=257, special_tokens=[])
    assert list(t.merges) == [(ord(" "), ord("a"))]


def test_merges_and_vocab_are_consistent():
    t = tok()
    assert len(t.merges) == 300 - 256 - 1
    assert len(t.vocab) == t.vocab_size
    for (a, b), new_id in t.merges.items():
        assert t.vocab[new_id] == t.vocab[a] + t.vocab[b]


def test_merge_rank_is_insertion_order_and_byte_ids_are_free():
    # GPT-2 files number their tokens arbitrarily: bytes are not ids 0-255 and a
    # later merge can have a smaller id. Encoding must not depend on either.
    vocab = {i: bytes([255 - i]) for i in range(256)}
    a, b, c = (255 - ord(ch) for ch in "abc")
    vocab[301], vocab[300] = b"bc", b"ab"
    t = BPETokenizer(merges={(b, c): 301, (a, b): 300}, vocab=vocab, special_ids={})
    assert t.encode("abc") == [a, 301]
    assert t.decode([a, 301]) == "abc"


def test_merges_compress():
    t = tok()
    assert len(t.encode(CORPUS)) < len(CORPUS.encode()) / 2


def test_literal_special_text_is_not_special():
    t = tok()
    ids = t.encode(f"a {EOT} b")
    assert t.special_ids[EOT] not in ids
    assert t.decode(ids) == f"a {EOT} b"


@pytest.mark.parametrize("allowed", ["all", {EOT}])
def test_special_allowed_when_asked(allowed):
    t = tok()
    assert t.encode(EOT, allowed_special=allowed) == [299]
    ids = t.encode(f"the cat{EOT}the mat", allowed_special=allowed)
    assert ids == t.encode("the cat") + [299] + t.encode("the mat")
    assert t.decode(ids) == f"the cat{EOT}the mat"


@pytest.mark.parametrize("bad", [{"<|typo|>"}, EOT, "ALL"])
def test_bad_allowed_special_rejected(bad):
    with pytest.raises(ValueError):
        tok().encode("hi", allowed_special=bad)


def test_training_never_learns_from_special_tokens():
    text = f"ab{EOT}cd{EOT}" * 50
    t = BPETokenizer.train(text, vocab_size=259, special_tokens=[EOT])
    assert sorted(t.vocab[i] for i in t.merges.values()) == [b"ab", b"cd"]


def test_save_load_identical(tmp_path):
    t = tok()
    t.save(tmp_path / "t.json")
    u = BPETokenizer.load(tmp_path / "t.json")
    assert u.encode(CORPUS) == t.encode(CORPUS)
    assert list(u.merges.items()) == list(t.merges.items())  # order is the rank
    assert u.vocab == t.vocab and u.special_ids == t.special_ids


def test_stream_decoder_never_splits_characters():
    t = tok()
    ids = t.encode("नमस्ते 🙂")
    sd = StreamDecoder(t)
    parts = [sd.push(i) for i in ids] + [sd.flush()]
    assert "".join(parts) == "नमस्ते 🙂" and all("\ufffd" not in p for p in parts)


def test_stream_decoder_one_byte_at_a_time():
    t = tok()
    sd = StreamDecoder(t)
    parts = [sd.push(b) for b in "🙂".encode()]  # ids 0-255 are the raw bytes
    assert parts == ["", "", "", "🙂"]


def test_stream_decoder_matches_decode_on_invalid_bytes_and_can_be_reused():
    # A model can generate any byte sequence, including broken UTF-8.
    t = tok()
    ids = [0xFF, ord("a"), 0xE0, 0xA4]  # bad byte, "a", unfinished character
    sd = StreamDecoder(t)
    assert "".join([sd.push(i) for i in ids] + [sd.flush()]) == t.decode(ids)
    assert sd.push(ord("b")) == "b"


def test_vocab_smaller_than_bytes_rejected():
    with pytest.raises(ValueError):
        BPETokenizer.train("x", vocab_size=100, special_tokens=[])


def test_text_too_small_for_vocab_size_rejected():
    with pytest.raises(ValueError):
        BPETokenizer.train("ab", vocab_size=300, special_tokens=[])


@pytest.mark.parametrize("specials", [[""], [EOT, EOT]])
def test_bad_special_tokens_rejected(specials):
    with pytest.raises(ValueError):
        BPETokenizer.train(CORPUS, vocab_size=300, special_tokens=specials)
