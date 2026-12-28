"""Read-only NRC baseline for the local development text. No model or network."""
from collections import Counter
import hashlib
from pathlib import Path
import sys

sys.path.insert(0, str(Path.cwd()))
from scripts import emotions, functions


def profile_counts(sentences, profile):
    morph = functions.morph_vocab
    lexicon, _ = emotions.load_lexicon(morph, profile)
    rows = emotions.count_chunks(sentences, len(sentences), lexicon, morph)[0]["sentences"]
    trust = emotions.KEYS.index("trust")
    sources = Counter(marker["lemma"] for row in rows for marker in row["markers"]
                      if trust in marker["categories"])
    return [row["counts"] for row in rows], sum(sources.values()), sources["что"]


def main():
    if len(sys.argv) != 2:
        raise SystemExit("Pass the local development text as the only argument.")
    data = Path(sys.argv[1]).read_bytes()
    if hashlib.sha256(data).hexdigest() != "af4634edda27fa54523f05b88a211c75a4f65052eaf5afd37d812b65ed4e8aa5":
        raise ValueError("This is not the reference development text.")
    text = functions.preprocess_text(data.decode("utf-8-sig"))
    sentences, _ = functions.extract_sentences_and_sections(text)
    raw, trust_a, what_a = profile_counts(sentences, "raw")
    edited, trust_b, what_b = profile_counts(sentences, "literary")
    changed = sum(a != b for a, b in zip(raw, edited, strict=True))
    values = (len(sentences), trust_a, what_a, trust_b, what_b, changed)
    if values != (13535, 8247, 2741, 5301, 0, 2830):
        raise ValueError(f"NRC baseline mismatch: {values}")
    print(f"Sentences: {len(sentences)}. Trust: {trust_a} -> {trust_b}. "
          f"Changed count vectors: {changed}. No human accuracy claim.")


if __name__ == "__main__":
    main()
