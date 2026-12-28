"""Reproduce the 2027 KubSU counts in the RusEmoLex worktree without writing reports."""
import hashlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path.cwd()))
from scripts import functions
from scripts import emotions as e

FILES = (
    "c3179f889a9dbb25d7e0bfcdcbe0c072725debf82939845d5a89b43ff363f333",
    "8541937749e57b5c8e06f3bb159d6ff3a60e5d0c757640901b4eb9c396394fe4",
)
EXPECTED = {10: (2068, 960, 548, 415, 145),
            100: (207, 181, 20, 6, 0), 1050: (20, 20, 0, 0, 0)}


def read_text(path, checksum):
    raw = Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != checksum:
        raise ValueError(f"Different input file: {path}")
    text = functions.preprocess_text(raw.decode("utf-8"))
    return functions.extract_sentences_and_sections(text)[0]


def check(actual, expected):
    if actual != expected:
        raise ValueError(f"Expected {expected}, got {actual}")


def main():
    if len(sys.argv) != 3:
        raise SystemExit("Run in the repository root with the novel and chapter paths.")
    novel, chapter = [read_text(p, sha) for p, sha in zip(sys.argv[1:], FILES)]
    check((len(novel), len(chapter)), (20672, 94))
    morph = functions.morph_vocab
    lexicon, _ = e.load_lexicon(morph)
    check((e.LABELS, len(lexicon)), (("Злость", "Грусть", "Радость", "Страх", "Удивление"), 999))
    for size, expected in EXPECTED.items():
        chunks = e.count_chunks(novel, size, lexicon, morph)
        leaders = [c["leaders"] for c in chunks]
        counts = (len(chunks), leaders.count([2]),
                  sum(len(x) == 1 and x != [2] for x in leaders),
                  sum(len(x) > 1 for x in leaders), leaders.count([]))
        check(counts, expected)
        if size == 10:
            check(chunks[0]["counts"], [0, 3, 2, 0, 0])
            check(chunks[1]["counts"], [0, 0, 7, 0, 0])
        if size == 100:
            check(chunks[0]["counts"], [3, 13, 26, 5, 1])
        share = 100 * counts[1] / (counts[1] + counts[2])
        check(round(share, 1), {10: 63.7, 100: 90.0, 1050: 100.0}[size])
        check(sum(c["words"] for c in chunks), 269439)
        check([sum(c["counts"][i] for c in chunks) for i in range(5)],
              [877, 1974, 4377, 954, 622])
        print(size, counts, f"{100 * counts[1] / counts[0]:.1f}%", flush=True)
    part = e.count_chunks(chapter, 3, lexicon, morph)
    check((part[4]["counts"], part[4]["words"]), ([0, 0, 0, 2, 0], 22))
    check((part[8]["counts"], part[8]["words"]), ([2, 2, 3, 0, 0], 46))
    check([sum(c["counts"][i] for c in part) for i in range(5)], [9, 10, 14, 12, 1])
    print("Chapter VII.XXXI verified")


if __name__ == "__main__":
    main()
