import os
import time
import pyarrow as pa
import pyarrow.parquet as pq
import torch
import datasets
import multiprocessing as mp
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
import multiprocessing.resource_tracker as rt

for name in ("semaphore", "Semaphore"):
    if name in rt._CLEANUP_FUNCS:
        del rt._CLEANUP_FUNCS[name]

HF_TOKEN = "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"
DATASET_IN = "karpathy/fineweb-edu-100b-shuffle"
OUT_DIR = "/root/dataset/translated_fw"
MODEL_NAME = "facebook/nllb-200-distilled-600M"
TGT_LANG = "ron_Latn"

BATCH_SIZE = 64
PROCESSES_PER_GPU = 1
SHARD_SIZE = 100000
COMPRESSION = "zstd"

def worker(in_q, out_q, gpu_id):
    torch.cuda.set_device(gpu_id)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, token=HF_TOKEN)
    model = AutoModelForSeq2SeqLM.from_pretrained(
        MODEL_NAME,
        dtype=torch.float16,
        device_map={"": f"cuda:{gpu_id}"},
        token=HF_TOKEN
    )
    forced_id = tokenizer.convert_tokens_to_ids(TGT_LANG)
    while True:
        batch = in_q.get()
        if batch is None:
            break
        texts = [x["text"] for x in batch]
        enc = tokenizer(
            texts,
            return_tensors="pt",
            padding=True,
            truncation=True
        ).to(f"cuda:{gpu_id}")
        gen = model.generate(
            **enc,
            forced_bos_token_id=forced_id,
            max_new_tokens=512
        )
        dec = tokenizer.batch_decode(gen, skip_special_tokens=True)
        out_q.put(dec)

def producer(in_q):
    ds = datasets.load_dataset(
        DATASET_IN,
        split="train",
        streaming=True
    )
    buf = []
    for item in ds:
        buf.append(item)
        if len(buf) == BATCH_SIZE:
            in_q.put(buf)
            buf = []
    if buf:
        in_q.put(buf)
    for _ in range(PROCESSES_PER_GPU * 2):
        in_q.put(None)

def save_shard(shard_list, shard_id):
    table = pa.table({"translation_ro": shard_list})
    out_path = f"{OUT_DIR}/shard_{shard_id}.parquet"
    pq.write_table(
        table,
        out_path,
        compression=COMPRESSION,
        use_dictionary=True
    )
    print("Saved shard", shard_id, "rows", len(shard_list), flush=True)

def consumer(out_q):
    if not os.path.exists(OUT_DIR):
        os.makedirs(OUT_DIR, exist_ok=True)
    shard = []
    shard_id = 0
    idle_rounds = 0
    while True:
        try:
            batch = out_q.get(timeout=60)
            idle_rounds = 0
        except:
            idle_rounds += 1
            if idle_rounds > 5:
                break
            continue
        for txt in batch:
            shard.append(txt)
        if len(shard) >= SHARD_SIZE:
            save_shard(shard, shard_id)
            shard = []
            shard_id += 1
    if shard:
        save_shard(shard, shard_id)

def main():
    start = time.time()
    mp.set_start_method("fork")
    ctx = mp.get_context("fork")
    in_q = ctx.Queue(maxsize=8)
    out_q = ctx.Queue(maxsize=8)

    workers = []
    for g in [0, 1]:
        for _ in range(PROCESSES_PER_GPU):
            p = ctx.Process(target=worker, args=(in_q, out_q, g))
            p.start()
            workers.append(p)

    prod = ctx.Process(target=producer, args=(in_q,))
    prod.start()

    consumer(out_q)

    prod.join()
    for p in workers:
        p.join()

    end = time.time()
    print("Total minutes:", round((end - start) / 60, 2), flush=True)

if __name__ == "__main__":
    main()
