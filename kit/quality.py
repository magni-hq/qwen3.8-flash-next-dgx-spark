"""GSM8K test split, first 100 questions, greedy chat decoding."""
import hashlib
import json
import re
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor

from accept import MODEL, post

SUFFIX = "\nSolve step by step. End with: Answer: <number>"


def download(url, digest, limit=None):
    headers = {"Range": f"bytes=0-{limit-1}"} if limit else {}
    with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=120) as response:
        data = response.read(limit)
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"Unexpected content at {url}")
    return data


def questions():
    data = download("https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/test.jsonl",
                    "3730d312f6e3440559ace48831e51066acaca737f6eabec99bccb9e4b3c39d14")
    return [json.loads(line) for line in data.splitlines()[:100]]


def score(url, row):
    message = {"role": "user", "content": row["question"] + SUFFIX}
    body = dict(model=MODEL, messages=[message], temperature=0, max_tokens=2048,
                chat_template_kwargs={"enable_thinking": False})
    with post(url.rstrip("/") + "/v1/chat/completions", body) as response:
        choice = json.load(response)["choices"][0]
    text = choice["message"]["content"].strip().replace(",", "")
    match = re.search(r"(?i)answer:\s*\$?(-?\d+(?:\.\d+)?)\.?\s*$", text)
    pred = match[1] if match and choice["finish_reason"] == "stop" else None
    gold = row["answer"].split("####")[-1].strip().replace(",", "")
    return dict(pred=pred, gold=gold, ok=pred == gold)


if __name__ == "__main__":
    url, destination = sys.argv[1:]
    with ThreadPoolExecutor(16) as pool:
        rows = list(pool.map(lambda q: score(url, q), questions()))
    report = dict(acc=sum(r["ok"] for r in rows) / len(rows), rows=rows)
    with open(destination, "w") as f:
        json.dump(report, f)
    print("GSM8K-100", report["acc"])
