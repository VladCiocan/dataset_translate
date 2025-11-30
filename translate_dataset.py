import os
import datasets
import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
from huggingface_hub import HfApi, HfFolder

HF_TOKEN = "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"
os.environ["HF_TOKEN"] = HF_TOKEN
HfFolder.save_token(HF_TOKEN)

DATASET_IN = "karpathy/fineweb-edu-100b-shuffle"
DATASET_OUT = "vladciocan88/ro-dataset-100b-translated"
MODEL_NAME = "facebook/nllb-200-distilled-600M"
SRC_LANG = "eng_Latn"
TGT_LANG = "ron_Latn"
BATCH_SIZE = 8

api = HfApi(token=HF_TOKEN)
api.create_repo(DATASET_OUT, exist_ok=True, repo_type="dataset")

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, token=HF_TOKEN)
model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME, torch_dtype=torch.float16, device_map="auto", token=HF_TOKEN)

ds = datasets.load_dataset(DATASET_IN, split="train", streaming=True)

def translate_batch(batch):
    texts = batch["text"]
    enc = tokenizer(texts, return_tensors="pt", padding=True, truncation=True).to("cuda")

    forced_id = tokenizer.convert_tokens_to_ids(TGT_LANG)

    gen = model.generate(
        **enc,
        forced_bos_token_id=forced_id,
        max_new_tokens=512
    )

    out = tokenizer.batch_decode(gen, skip_special_tokens=True)
    return {"translation_ro": out}

def batch_iter(stream, batch_size):
    buf = []
    for x in stream:
        buf.append(x)
        if len(buf) == batch_size:
            yield buf
            buf = []
    if buf:
        yield buf

shard = []

for batch in batch_iter(ds, BATCH_SIZE):
    texts = [x["text"] for x in batch]
    out = translate_batch({"text": texts})
    for i in range(len(texts)):
        shard.append({"text": texts[i], "translation_ro": out["translation_ro"][i]})
    if len(shard) >= 5000:
        table = datasets.Dataset.from_list(shard)
        table.push_to_hub(DATASET_OUT, split="train", token=HF_TOKEN, shard_size="500MB")
        shard = []

if shard:
    table = datasets.Dataset.from_list(shard)
    table.push_to_hub(DATASET_OUT, split="train", token=HF_TOKEN, shard_size="500MB")
