#!/usr/bin/env python3
"""Render real-text prompts with the checkpoint's own chat template (runs on the laptop, never on the Sparks).

Two sets, rendered exactly as the server's chat endpoint renders them (thinking off, as served):
  gsm8k     the kit's GSM8K-100 questions with quality.py's instruction suffix (math answers)
  sharegpt  64 single-turn ShareGPT chats, user turn taken from the GB10 race's panel (open chat)

Output: JSON list of {"id", "set", "text", "messages"}; accept.py sends "text" to /generate and
checks one rendering against /v1/chat/completions' prompt_tokens before trusting the rest.

Usage: render_prompts.py TOKENIZER_CONFIG GSM8K_JSON SHAREGPT_PANEL OUT_JSON
"""
import json
import re
import sys

import jinja2

GSM8K_SUFFIX = "\nSolve step by step. End with: Answer: <number>"  # quality.py's exact suffix
USER_TURN = re.compile(r"<\|im_start\|>user\n(.*?)<\|im_end\|>", re.S)


def make_renderer(tokenizer_config_path):
    template_src = json.load(open(tokenizer_config_path))["chat_template"]
    env = jinja2.Environment(trim_blocks=True, lstrip_blocks=True, extensions=["jinja2.ext.loopcontrols"])

    def raise_exception(msg):
        raise jinja2.exceptions.TemplateError(msg)

    env.globals["raise_exception"] = raise_exception
    template = env.from_string(template_src)

    def render(messages):
        return template.render(messages=messages, add_generation_prompt=True, enable_thinking=False)

    return render


def main(tok_cfg, gsm8k_path, sharegpt_path, out_path):
    render = make_renderer(tok_cfg)
    rows = []
    for i, q in enumerate(json.load(open(gsm8k_path))):
        msgs = [{"role": "user", "content": q["q"] + GSM8K_SUFFIX}]
        rows.append({"id": f"gsm8k-{i:03d}", "set": "gsm8k", "text": render(msgs), "messages": msgs})
    skipped = 0
    for i, item in enumerate(json.load(open(sharegpt_path))):
        turns = USER_TURN.findall(item["prompt"])
        if len(turns) != 1 or not turns[0].strip():
            skipped += 1  # multi-turn or empty: keep the set single-turn and comparable
            continue
        msgs = [{"role": "user", "content": turns[0]}]
        rows.append({"id": f"sharegpt-{i:03d}", "set": "sharegpt", "text": render(msgs), "messages": msgs})
    json.dump(rows, open(out_path, "w"), indent=1)
    counts = {s: sum(r["set"] == s for r in rows) for s in ("gsm8k", "sharegpt")}
    print(f"rendered {counts} (sharegpt skipped {skipped}) -> {out_path}")
    print("sample tail:", repr(rows[0]["text"][-120:]))


if __name__ == "__main__":
    if len(sys.argv) != 5:
        sys.exit(__doc__)
    main(*sys.argv[1:])
