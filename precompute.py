from typing import List
import torch
from transformers import T5EncoderModel, T5Tokenizer
import json
import tqdm
import webdataset as wds
import pathlib
from concurrent.futures import (
    ProcessPoolExecutor,
    as_completed,
)
from msgpack_tensor import packb

torch.backends.cuda.matmul.allow_tf32 = True


def prepare(
    index: int,
    prompt: str,
    in_embeds: torch.Tensor,
    out_embeds: torch.Tensor,
):
    return {
        "__key__": str(index).zfill(8),
        "in.tensor": packb(in_embeds.unsqueeze(0)),
        "out.tensor": packb(out_embeds.unsqueeze(0)),
        "prompt.txt": prompt.encode(),
    }


@torch.no_grad()
def precompute(
    prompts: List[str],
    tokenizer: T5Tokenizer,
    in_model: T5EncoderModel,
    out_model: T5EncoderModel,
    sink: wds.ShardWriter,
    executor: ProcessPoolExecutor,
    out_dtype: torch.dtype = torch.float32,
    max_seq_length: int = 512,
    batch_size: int = 16,
):
    pbar = tqdm.tqdm(total=len(prompts))
    count = 0
    futures = {}
    while prompts:
        batch = prompts[:batch_size]
        device = in_model.device
        input_ids: torch.Tensor = tokenizer(
            text=batch,
            padding="max_length",
            max_length=max_seq_length,
            truncation=True,
            return_length=False,
            return_overflowing_tokens=False,
            return_tensors="pt",
        ).input_ids
        input_ids = input_ids.to(device, non_blocking=True)
        in_embeds = (
            in_model.forward(input_ids)
            .last_hidden_state.to(out_dtype, non_blocking=True)
            .cpu()
        )
        out_embeds = (
            out_model.forward(input_ids)
            .last_hidden_state.to(out_dtype, non_blocking=True)
            .cpu()
        )
        for idx, prompt in enumerate(batch):
            futures[
                executor.submit(
                    prepare, count, prompt, in_embeds[idx, ...], out_embeds[idx, ...]
                )
            ] = count
            count += 1
            if len(futures) >= 1000:
                for future in as_completed(futures):
                    result = future.result()
                    sink.write(result)
                futures = {}
        del prompts[:batch_size]
        pbar.update(batch_size)


if __name__ == "__main__":

    BASE = pathlib.Path("/home/ubuntu/t5")
    BASE.mkdir(exist_ok=True)
    SHARD_BASE = BASE / "shards"
    SHARD_BASE.mkdir(exist_ok=True)

    sink = wds.ShardWriter(
        f"{str(SHARD_BASE)}/t5-%05d.tar",
        maxcount=1000,
        maxsize=3e9,
        encoder=False,
        start_shard=99,
    )

    max_seq_length = 512
    with open("prompts.json", "r", encoding="utf-8") as f:
        prompts = json.load(f)
    eval_prompts = prompts[:1000]
    prompts = prompts[150000:200000]
    t5_small = (
        T5EncoderModel.from_pretrained(
            "google/t5-v1_1-small",
            torch_dtype=torch.bfloat16,
            cache_dir="/home/ubuntu/models",
        )
        .to("cuda", non_blocking=True)
        .eval()
    )
    t5_xxl = (
        T5EncoderModel.from_pretrained(
            "mcmonkey/google_t5-v1_1-xxl_encoderonly",
            torch_dtype=torch.bfloat16,
            cache_dir="/home/ubuntu/models",
        )
        .to("cuda", non_blocking=True)
        .eval()
    )
    tokenizer = T5Tokenizer.from_pretrained(
        "google/t5-v1_1-xxl", cache_dir="/home/ubuntu/models"
    )
    executor = ProcessPoolExecutor(max_workers=16)
    precompute(
        prompts=prompts,
        tokenizer=tokenizer,
        in_model=t5_small,
        out_model=t5_xxl,
        out_dtype=torch.bfloat16,
        max_seq_length=max_seq_length,
        batch_size=16,
        sink=sink,
        executor=executor,
    )
    executor.shutdown(wait=True)
