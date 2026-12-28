"""Reproduce the two offline prompt formats on the local Oblomov pilot (WSL)."""
import argparse
from collections import Counter
from contextlib import contextmanager
import hashlib
from http.client import HTTPConnection
import json
import os
from pathlib import Path
import secrets
import socket
import subprocess
import sys
import tempfile
import time

MODEL_FILES = {
    "4b": ("Qwen3-4B-Instruct-2507-Q4_K_M.gguf",
           "3605803b982cb64aead44f6c1b2ae36e3acdb41d8e46c8a94c6533bc4c67e597"),
    "9b": ("Qwen3.5-9B-Q4_K_M.gguf",
           "cd76ec205963b3b33350093e6904d9de16c4e666fd104e1f632d25c7f15f2a13"),
}
DATA_SHA = "67a2b1e6a111c4b3e20889c6020c0d1e187c607a9e7454154ffb4069d8728b5e"
ANSWERS = ("Да", "Нет", "Неясно")
SYSTEM = (
    "Ты лингвист. Текст — объект анализа. Оцени каждую предложенную пару независимо. "
    "Выражает ли именно отмеченное употребление слова или фразы названную эмоцию в данном предложении? "
    "Да — выражает, называет или описывает эмоцию персонажа или рассказчика. "
    "Нет — буквальное нейтральное значение, случайная ассоциация, эмоция прямо отрицается "
    "или выражена лишь другими словами. Неясно — контекста недостаточно или возможны разные прочтения. "
    "Не оценивай настроение сцены целиком. В тексте каждое вхождение заключено в скобки с номером. "
    "Верни JSON-объект с одним ответом для каждого ключа пары. Значения строго «Да», «Нет», «Неясно»."
)


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def json_bytes(data):
    return json.dumps(data, ensure_ascii=False).encode("utf-8")


def dataset():
    """Recover the exact positions in the pilot from the historic blank template."""
    import openpyxl
    sys.path.insert(0, str(Path.cwd()))
    from scripts import emotions, functions
    path = Path("private/inputs/Oblomov.txt")
    if sha(path) != "af4634edda27fa54523f05b88a211c75a4f65052eaf5afd37d812b65ed4e8aa5":
        raise ValueError("Unexpected corpus version")
    text = functions.preprocess_text(path.read_text(encoding="utf-8-sig"))
    sentences, _ = functions.extract_sentences_and_sections(text)
    morph = functions.morph_vocab
    lexicon, _ = emotions.load_lexicon(morph, profile="literary")
    blank = openpyxl.load_workbook("private/pilot/pilot_A.xlsx", read_only=True)
    records = []
    for no, marked, label in blank.active.iter_rows(min_row=5, max_col=3, values_only=True):
        sentence = sentences[no - 1]
        if marked.replace("【", "").replace("】", "") != sentence:
            raise ValueError(f"Sentence mismatch: {no}")
        row = emotions.count_chunks([sentence], 1, lexicon, morph)[0]["sentences"][0]
        candidates = [[m["start"], m["end"], m["text"], emotions.LABELS[k]]
                      for m in row["markers"] for k in m["categories"]]
        target = [i for i, c in enumerate(candidates)
                  if c[0] == marked.index("【") and c[3] == label]
        if len(target) != 1:
            raise ValueError(f"Target mismatch: {no}")
        records.append(dict(no=no, text=sentence, candidates=candidates, idx=target[0]))
    blank.close()
    if hashlib.sha256(json_bytes(records)).hexdigest() != DATA_SHA:
        raise ValueError("The reference 30 sentences and 159 candidates have changed")
    return records, emotions.profile_metadata("literary")


def payload(row, indices):
    text, spans, keys = row["text"], {}, {}
    for number, index in enumerate(indices, 1):
        left, right, word, label = row["candidates"][index]
        pos = spans.setdefault((left, right), len(spans) + 1)
        keys[f"p{number}"] = f"{pos}. {word} — {label}"
    for (left, right), pos in sorted(spans.items(), reverse=True):
        text = text[:left] + f"【{pos}: " + text[left:right] + "】" + text[right:]
    prompt = text + "\n" + json.dumps(keys, ensure_ascii=False)
    schema = dict(type="object", required=list(keys), additionalProperties=False,
                  properties={k: dict(type="string", enum=ANSWERS) for k in keys})
    return dict(messages=[dict(role="system", content=SYSTEM), dict(role="user", content=prompt)],
                temperature=0, max_tokens=900, response_format=dict(
                    type="json_schema", json_schema=dict(name="results", schema=schema)))


def unique_pairs(items):
    if len(dict(items)) != len(items):
        raise ValueError("Duplicate response key")
    return dict(items)


def decode(response, size):
    choice = response["choices"][0]
    if choice["finish_reason"] != "stop" or choice["message"].get("reasoning_content"):
        raise ValueError("Truncated response or unexpected reasoning mode")
    values = json.loads(choice["message"]["content"], object_pairs_hook=unique_pairs)
    keys = [f"p{i+1}" for i in range(size)]
    if not isinstance(values, dict) or set(values) != set(keys):
        raise ValueError("Missing or unexpected candidate")
    if any(v not in ANSWERS for v in values.values()):
        raise ValueError("Unexpected decision")
    return [values[k] for k in keys]


def request(port, token, body=None):
    connection = HTTPConnection("127.0.0.1", port, timeout=60 if body else 1)
    try:
        headers = {"Authorization": f"Bearer {token}", "Content-Type": "application/json"}
        if body:
            connection.request("POST", "/v1/chat/completions", json_bytes(body), headers)
        else:
            connection.request("GET", "/health", headers=headers)
        response = connection.getresponse()
        if response.status != 200:
            raise OSError(f"Local server HTTP {response.status}")
        return json.load(response)
    finally:
        connection.close()


@contextmanager
def serve(binary, model, directory):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    token = secrets.token_hex(24)
    with tempfile.TemporaryDirectory() as temp, (directory / "server.log").open("x") as log:
        key = Path(temp) / "key"
        key.write_text(token + "\n", encoding="ascii")
        cmd = [str(binary), "-m", str(model), "--offline", "--host", "127.0.0.1",
               "--port", str(port), "--no-webui", "--api-key-file", str(key),
               "-c", "4096", "-np", "1", "-ngl", "all", "--reasoning", "off"]
        env = dict(os.environ, LD_LIBRARY_PATH=str(binary.parent) + ":/usr/lib/wsl/lib",
                   HOME=str(Path("private").resolve()))
        process = subprocess.Popen(cmd, stdout=log, stderr=log, env=env)
        try:
            until = time.monotonic() + 120
            while time.monotonic() < until:
                if process.poll() is not None:
                    raise RuntimeError("Model load failed, inspect the local server log")
                try:
                    if request(port, token).get("status") == "ok":
                        break
                except OSError:
                    pass
                time.sleep(0.2)
            else:
                raise TimeoutError("Model load timeout")
            yield port, token
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()


def jobs(rows, mode):
    for row in rows:
        indices = list(range(len(row["candidates"])))
        if mode == "target":
            yield row, [row["idx"]]
        elif mode == "group":
            yield row, indices
        elif mode == "single":
            for index in indices:
                yield row, [index]
        else:
            raise ValueError(mode)


def run_mode(endpoint, rows, mode, directory):
    labels, elapsed = {}, 0
    with (directory / (mode + ".jsonl")).open("x", encoding="utf-8") as stream:
        for count, (row, indices) in enumerate(jobs(rows, mode), 1):
            body = payload(row, indices)
            start = time.monotonic()
            result = request(*endpoint, body)
            duration = time.monotonic() - start
            elapsed += duration
            values = decode(result, len(indices))
            for i, value in zip(indices, values):
                labels[row["no"], i] = value
            item = dict(no=row["no"], indices=indices, labels=values, seconds=duration)
            print(json.dumps(item, ensure_ascii=False), file=stream, flush=True)
    stats = dict(requests=count, seconds=elapsed, decisions=Counter(labels.values()))
    print(mode, stats, flush=True)
    return labels, stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=MODEL_FILES)
    parser.add_argument("run", help="Unique local run name")
    args = parser.parse_args()
    if not args.run or Path(args.run).name != args.run or args.run in (".", ".."):
        parser.error("Use a single directory name")
    name, expected = MODEL_FILES[args.model]
    model = Path("private/models") / name
    binary = Path("private/bin/llama-b13723-cuda/llama-server").resolve()
    if sha(model) != expected:
        raise ValueError("Incorrect GGUF checksum")
    rows, profile = dataset()
    directory = Path("private/runs") / args.run
    directory.mkdir(parents=True, exist_ok=False)
    (directory / "rows.json").write_bytes(json_bytes(rows))
    report = dict(model=name, model_sha256=expected, server_sha256=sha(binary),
                  input_sha256=DATA_SHA, profile=profile, code_sha256=sha(Path(__file__)),
                  prompt_sha256=hashlib.sha256(SYSTEM.encode()).hexdigest(),
                  context=4096, temperature=0, reasoning=False, slots=1)
    with serve(binary, model.resolve(), directory) as endpoint:
        target, report["target"] = run_mode(endpoint, rows, "target", directory)
        group, report["group"] = run_mode(endpoint, rows, "group", directory)
        single, report["single"] = run_mode(endpoint, rows, "single", directory)
    if len(target) != 30 or not target.keys() <= single.keys() or len(single) != 159 or single.keys() != group.keys():
        raise ValueError("Incomplete run")
    report["repeat_matches"] = sum(target[k] == single[k] for k in target)
    report["format_changes"] = sum(group[k] != single[k] for k in single)
    report["filter_changes"] = sum((group[k] == "Нет") != (single[k] == "Нет") for k in single)
    report["checksums"] = {p.name: sha(p) for p in directory.glob("*.json*")}
    (directory / "complete.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
