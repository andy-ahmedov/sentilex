"""Audit two finished runs. Only score the 30 targets after independent review."""
import argparse
from collections import Counter
import json
from pathlib import Path

import openpyxl

from pilot import ANSWERS, DATA_SHA, MODEL_FILES, jobs, sha, unique_pairs


def read_run(folder, model):
    report = json.loads((folder / "complete.json").read_text(encoding="utf-8"))
    if (report["model"], report["model_sha256"]) != MODEL_FILES[model]:
        raise ValueError(f"Wrong model in {folder}")
    if report["input_sha256"] != DATA_SHA or sha(folder / "rows.json") != DATA_SHA:
        raise ValueError("Unexpected pilot inputs")
    rows = json.loads((folder / "rows.json").read_text(encoding="utf-8"))
    results = {}
    for mode in ("target", "single", "group"):
        path = folder / (mode + ".jsonl")
        if sha(path) != report["checksums"][path.name]:
            raise ValueError(f"Changed file: {path}")
        answers = {}
        with path.open(encoding="utf-8") as stream:
            for (row, indices), line in zip(jobs(rows, mode), stream, strict=True):
                item = json.loads(line)
                if item["no"] != row["no"] or item["indices"] != indices:
                    raise ValueError(f"Wrong keys in {path}")
                for idx, value in zip(indices, item["labels"], strict=True):
                    if value not in ANSWERS:
                        raise ValueError(f"Invalid label in {path}")
                    answers[row["no"], idx] = value
        results[mode] = answers
    return rows, report, results


def changes(a, b):
    if a.keys() != b.keys():
        raise ValueError("Mismatched keys")
    return dict(labels=sum(a[k] != b[k] for k in a),
                actions=sum((a[k] == "Нет") != (b[k] == "Нет") for k in a))


def prompts(rows):
    expected = {}
    for row in rows:
        left, right, word, label = row["candidates"][row["idx"]]
        text = row["text"]
        expected[row["no"]] = (text[:left] + "【" + word + "】" + text[right:], label)
    return expected


def normalize_markers(text):
    # Allow plain square brackets when the workbook font lacks CJK glyphs.
    if isinstance(text, str) and "【" not in text:
        return text.replace("[", "【").replace("]", "】")
    return text


def read_form(path, code, rows):
    expected = prompts(rows)
    book = openpyxl.load_workbook(path, read_only=True, keep_links=False)
    try:
        sheet = book["Разметка"]
        if f"Бланк {code} " not in str(sheet["A1"].value):
            raise ValueError(f"Ожидался бланк {code}")
        answers = {}
        for no, marked, label, value in sheet.iter_rows(
                min_row=5, max_row=4 + len(rows), max_col=4, values_only=True):
            if no in answers or expected.get(no) != (normalize_markers(marked), label):
                raise ValueError(f"Бланк {code}, повтор или изменение данных, № {no}")
            if value not in ANSWERS:
                raise ValueError(f"Бланк {code}, пропуск или неверный ответ, № {no}")
            answers[no] = value
        if answers.keys() != expected.keys():
            raise ValueError(f"Неполный бланк {code}")
        return answers
    finally:
        book.close()


def read_decisions(path, rows, a, b):
    if path.suffix.lower() != ".xlsx":
        return json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=unique_pairs)
    expected = prompts(rows)
    book = openpyxl.load_workbook(path, read_only=True, keep_links=False)
    try:
        result = {}
        if "Согласование" in book.sheetnames:
            sheet = book["Согласование"]
        elif book.sheetnames == ["Разметка"] and book.active["F4"].value == "Общий ответ":
            sheet = book.active
        else:
            raise ValueError("Ожидался лист согласования с общим ответом в столбце F")
        for record in sheet.iter_rows(min_row=5, max_col=6, values_only=True):
            if all(v is None for v in record):
                continue
            no, text, label, first, second, decision = record
            if (str(no) in result or expected.get(no) != (normalize_markers(text), label)
                    or first != a[no] or second != b[no] or first == second):
                raise ValueError(f"Повтор или изменение данных при согласовании, № {no}")
            if decision not in ANSWERS:
                raise ValueError(f"Нужно общее решение, № {no}")
            result[str(no)] = decision
        return result
    finally:
        book.close()


def review(a, b, decisions=None):
    if a.keys() != b.keys():
        raise ValueError("Бланки содержат разные номера")
    disputes = sorted(n for n in a if a[n] != b[n])
    n, agreed = len(a), len(a) - len(disputes)
    left, right = Counter(a.values()), Counter(b.values())
    expected = sum(left[k] * right[k] for k in ANSWERS)
    denominator = n * n - expected
    kappa = (n * agreed - expected) / denominator if denominator else None
    result = dict(agreed=agreed, total=n, disputes=disputes, kappa=kappa,
                  opposite=sum("Неясно" not in (a[k], b[k]) for k in disputes),
                  both_unclear=sum(a[k] == b[k] == "Неясно" for k in a))
    if disputes and decisions is None:
        return result, None
    if decisions is None:
        decisions = {}
    if (not isinstance(decisions, dict) or set(decisions) != {str(n) for n in disputes}
            or any(v not in ANSWERS for v in decisions.values())):
        raise ValueError("Укажите по одному согласованному решению только для спорных номеров")
    return result, {n: decisions.get(str(n), a[n]) for n in a}


def score(gold, labels):
    if gold.keys() != labels.keys():
        raise ValueError("Missing or unexpected target")
    clear = [k for k in gold if gold[k] != "Неясно"]
    return dict(clear=len(clear), excluded=len(gold) - len(clear),
                exact=sum(labels[k] == gold[k] for k in clear),
                unclear_model=sum(labels[k] == "Неясно" for k in clear),
                correct_actions=sum((labels[k] == "Нет") == (gold[k] == "Нет") for k in clear),
                removed_false=sum(labels[k] == gold[k] == "Нет" for k in clear),
                lost_true=sum(labels[k] == "Нет" and gold[k] == "Да" for k in clear))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run4", type=Path)
    parser.add_argument("run9", type=Path)
    parser.add_argument("--forms", nargs=2, type=Path, metavar=("A", "B"))
    parser.add_argument("--decisions", type=Path, help="Completed consensus XLSX or JSON keyed by disputed sentence numbers")
    args = parser.parse_args()
    if args.decisions and not args.forms:
        parser.error("--decisions requires --forms")
    rows, first, four = read_run(args.run4, "4b")
    _, second, nine = read_run(args.run9, "9b")
    for field in ("server_sha256", "profile", "code_sha256", "prompt_sha256",
                  "context", "temperature", "reasoning", "slots"):
        if first[field] != second[field]:
            raise ValueError(f"Different {field}")
    output = {"single_between_models": changes(four["single"], nine["single"])}
    targets = {}
    for name, run in (("4b", four), ("9b", nine)):
        selected = {k: run["single"][k] for k in run["target"]}
        output[name] = dict(format_changes=changes(run["single"], run["group"]),
                            repeat_changes=changes(selected, run["target"]))
        targets[name] = {no: v for (no, idx), v in selected.items()}
    if args.forms:
        a, b = [read_form(p, code, rows) for p, code in zip(args.forms, "AB")]
        decisions = read_decisions(args.decisions, rows, a, b) if args.decisions else None
        output["review"], gold = review(a, b, decisions)
        if gold is not None:
            output["gold_yes"] = list(gold.values()).count("Да")
            output["gold_no"] = list(gold.values()).count("Нет")
            output["scores"] = {name: score(gold, values) for name, values in targets.items()}
    print(json.dumps(output, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
