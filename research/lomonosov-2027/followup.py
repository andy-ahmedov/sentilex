"""Paired, offline single-target comparison. Inference never reads filled forms."""
import argparse
from collections import Counter
import json
from pathlib import Path
import random
import sys
import time

import pilot
from compare import read_decisions, read_form, review, score

SEED = 20261229
PER_CATEGORY = 6
INSTRUCTION = (
    "Ты лингвист. Текст — объект анализа. Оцени одно выделенное вхождение в одном предложении. "
    "Выражает, называет или описывает ли именно оно указанную эмоцию персонажа или рассказчика? "
    "Сначала определи его смысл и грамматическую роль в контексте. "
    "Да — слово прямо называет эмоцию или участвует в её описании. Учитывай прошлое переживание, "
    "эмоцию, приписанную другому, и просьбу не испытывать названную эмоцию. "
    "Нет — сам факт эмоции прямо отрицается. Проверь, к чему относится отрицание. "
    "Также ответь Нет, если выделение лишь указывает на предмет, лицо, взаимность, время или способ "
    "действия, а связь с эмоцией основана только на ассоциации или на других словах. "
    "Для жеста или внешнего признака проверь, связывает ли контекст именно этот признак с эмоцией. "
    "Неясно — есть несколько правдоподобных прочтений или предложения недостаточно. "
    "Не додумывай событий и не переноси настроение всей сцены на отдельное слово. "
    "Вхождение отмечено скобками с номером. Верни JSON-объект с одним ответом для ключа пары. "
    "Значения строго «Да», «Нет», «Неясно»."
)
PROMPTS = {"v1": pilot.SYSTEM, "v2": INSTRUCTION}


def select(sentences, originals, categories, per_category=PER_CATEGORY):
    """Shuffle occurrences before selection. No model predictions or human labels."""
    excluded, lemmas, texts = set(), set(), set()
    for row in originals:
        no = row["no"]
        start, end = row["candidates"][row["idx"]][:2]
        source = sentences[no - 1]
        if source["text"] != row["text"]:
            raise ValueError("Pilot sentence changed")
        match, = [m for m in source["markers"] if (m["start"], m["end"]) == (start, end)]
        lemmas.add(match["lemma"])
        texts.add(row["text"].casefold())
        excluded.update((no - 1, no, no + 1))

    pool = []
    for s in sentences:
        text = s["text"]
        if (s["number"] in excluded or not 38 <= len(text) <= 190 or text[-1] not in ".!?»"
                or text.count("«") != text.count("»") or any(c in text for c in "[]【】")):
            continue
        for m in s["markers"]:
            for index in m["categories"]:
                pool.append((s, m, categories[index]))
    random.Random(SEED).shuffle(pool)
    result, totals = [], Counter()
    for s, m, label in pool:
        text, lemma = s["text"], m["lemma"]
        if totals[label] >= per_category or lemma in lemmas or text.casefold() in texts:
            continue
        span = [m["start"], m["end"], m["text"], label]
        if text[span[0]:span[1]] != m["text"]:
            raise ValueError("Wrong marker bounds")
        result.append(dict(no=s["number"], text=text, candidates=[span], idx=0, lemma=lemma))
        texts.add(text.casefold())
        lemmas.add(lemma)
        totals[label] += 1
        if len(result) == per_category * len(categories):
            return result
    raise ValueError("Too few unique items")


def datasets():
    originals, profile = pilot.dataset()
    sys.path.insert(0, str(Path.cwd()))
    from scripts import emotions, functions
    text = Path("private/inputs/Oblomov.txt").read_text(encoding="utf-8-sig")
    sentences, _ = functions.extract_sentences_and_sections(functions.preprocess_text(text))
    lexicon, _ = emotions.load_lexicon(functions.morph_vocab, profile="literary")
    details = emotions.count_chunks(sentences, len(sentences), lexicon, functions.morph_vocab)
    development = select(details[0]["sentences"], originals, emotions.LABELS)
    return {"pilot": originals, "dev": development}, profile


def predict(endpoint, rows, instruction):
    responses = []
    for row, indices in pilot.jobs(rows, "target"):
        request = pilot.payload(row, indices)
        request["messages"][0]["content"] = instruction
        start = time.monotonic()
        value, = pilot.decode(pilot.request(*endpoint, request), 1)
        responses.append(dict(no=row["no"], idx=indices[0], label=value,
                              seconds=time.monotonic() - start))
    return responses


def run(folder):
    data, profile = datasets()
    binary = Path("private/bin/llama-b13723-cuda/llama-server").resolve()
    folder.mkdir(parents=True, exist_ok=False)
    report = dict(profile=profile, seed=SEED, per_category=PER_CATEGORY,
                  pilot_sha256=pilot.sha(Path(pilot.__file__)), script_sha256=pilot.sha(Path(__file__)),
                  server_sha256=pilot.sha(binary), models=pilot.MODEL_FILES,
                  temperature=0, context=4096, reasoning=False, slots=1, files={})

    def save(name, value):
        file = folder / name
        file.write_bytes(pilot.json_bytes(value))
        report["files"][name] = pilot.sha(file)

    save("instructions.json", PROMPTS)
    for name, rows in data.items():
        save(name + ".json", rows)
    for model, (name, expected) in pilot.MODEL_FILES.items():
        weights = Path("private/models") / name
        if pilot.sha(weights) != expected:
            raise ValueError("Unexpected GGUF file")
        subdir = folder / model
        subdir.mkdir()
        with pilot.serve(binary, weights.resolve(), subdir) as endpoint:
            for split, rows in data.items():
                for version, instruction in PROMPTS.items():
                    answers = predict(endpoint, rows, instruction)
                    save(f"{model}/{split}-{version}.json", answers)
                    print(model, split, version, len(answers), "responses", flush=True)
    (folder / "complete.json").write_bytes(pilot.json_bytes(report))


def read(folder, split):
    report = json.loads((folder / "complete.json").read_bytes())

    def load(name):
        file = folder / name
        if pilot.sha(file) != report["files"][name]:
            raise ValueError(f"Changed file: {name}")
        return json.loads(file.read_bytes(), object_pairs_hook=pilot.unique_pairs)

    if (load("instructions.json") != PROMPTS or report["models"] != json.loads(pilot.json_bytes(pilot.MODEL_FILES))
            or report["files"]["pilot.json"] != pilot.DATA_SHA):
        raise ValueError("Different instructions, weights or pilot")
    rows = load(split + ".json")
    count = 30 if split == "pilot" else 8 * PER_CATEGORY
    if len(rows) != count or len({r["no"] for r in rows}) != count:
        raise ValueError("Missing or repeated items")
    models = {}
    for model in pilot.MODEL_FILES:
        for version in PROMPTS:
            answers = load(f"{model}/{split}-{version}.json")
            labels = {}
            for row, answer in zip(rows, answers, strict=True):
                if (row["no"] != answer["no"] or row["idx"] != answer["idx"]
                        or answer["label"] not in pilot.ANSWERS):
                    raise ValueError("Invalid prediction")
                labels[row["no"]] = answer["label"]
            models[f"{model}-{version}"] = labels
    return rows, models


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("run", "pilot", "dev"))
    parser.add_argument("name")
    parser.add_argument("--forms", nargs=2, type=Path)
    parser.add_argument("--decisions", type=Path)
    args = parser.parse_args()
    if not args.name or Path(args.name).name != args.name or args.name in (".", ".."):
        parser.error("Use a single local run name")
    folder = Path("private/runs") / args.name
    if args.action == "run":
        if args.forms or args.decisions:
            parser.error("Inference does not take annotations")
        run(folder)
        return
    if not args.forms:
        parser.error("Scoring requires --forms A.xlsx B.xlsx")
    rows, models = read(folder, args.action)
    a, b = [read_form(p, code, rows) for p, code in zip(args.forms, "AB")]
    decisions = read_decisions(args.decisions, rows, a, b) if args.decisions else None
    stats, gold = review(a, b, decisions)
    output = {"review": stats}
    if gold is not None:
        output["human"] = Counter(gold.values())
        output["scores"] = {name: score(gold, labels) for name, labels in models.items()}
    print(json.dumps(output, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
