"""Build a public replacement panel locally without uploading any conversations."""
import json
import tempfile
from pathlib import Path
from quality import download, questions
from render_prompts import main


def prepare():
    tokenizer = download("https://huggingface.co/RadixArk/Qwen3.8-Flash-Next-NVFP4/resolve/main/tokenizer_config.json",
                         "b11349aafa7cdc6a320767cf7ceb29ed82f7eda5d65e8e0819e76f0ce947bf27")
    data = download("https://huggingface.co/datasets/anon8231489123/ShareGPT_Vicuna_unfiltered/resolve/"
                    "192ab2185289094fc556ec8ce5ce1e8e587154ca/ShareGPT_V3_unfiltered_cleaned_split.json",
                    "09c76818e8191d4fe9f23f6a259483c31b06f5b20c7aa801d1c1591a7f96f849", 1048576)
    text = data.decode(errors="ignore").lstrip()[1:]
    panel = []
    while len(panel) < 64:
        text = text.lstrip(", \r\n\t")
        item, end = json.JSONDecoder().raw_decode(text)
        text = text[end:]
        if not item["conversations"]:
            continue
        turn = item["conversations"][0]
        value = turn["value"].strip()
        if turn["from"] == "human" and 0 < len(value) <= 1500 and "<|" not in value:
            panel.append({"prompt": "<|im_start|>user\n" + value + "<|im_end|>"})
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root/"config").write_bytes(tokenizer)
        (root/"gsm").write_text(json.dumps([{"q": q["question"]} for q in questions()]))
        (root/"panel").write_text(json.dumps(panel))
        main(root/"config", root/"gsm", root/"panel", Path(__file__).with_name("prompts-real.json"))


if __name__ == "__main__":
    prepare()
