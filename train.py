import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from safetensors.torch import load_file, save_file
import tqdm
import webdataset as wds
from msgpack_tensor import unpackb
from t5adapter_model import T5Adapter

torch.backends.cuda.matmul.allow_tf32 = True


def train(
    adapter: T5Adapter,
    train_loader: DataLoader,
    epochs: int = 20,
    lr: float = 1e-4,
):
    best_loss = 999.0
    optimizer = optim.AdamW(adapter.parameters(), lr=lr)
    criterion = nn.L1Loss()

    for epoch in tqdm.tqdm(range(epochs), desc="epoch"):
        adapter.train()
        epoch_loss = 0.0
        sample_count = 0

        with tqdm.tqdm(train_loader, desc="train") as pbar:
            for in_embed, out_embed in pbar:
                optimizer.zero_grad()
                adapter_embed = adapter(
                    in_embed.to("cuda", torch.float32, non_blocking=True)
                )
                loss: torch.Tensor = criterion(
                    adapter_embed,
                    out_embed.to("cuda", torch.float32, non_blocking=True),
                )
                loss.backward()
                optimizer.step()
                # scheduler.step()
                loss_val = loss.item()
                epoch_loss += loss_val
                pbar.set_postfix({"loss": loss_val})
                sample_count += 1

        avg_loss = epoch_loss / sample_count
        print(f"Train Epoch [{epoch + 1}/{epochs}] Loss: {avg_loss:.6f}")

        if avg_loss < best_loss:
            save_file(
                adapter.state_dict(),
                f"t5adapter_final.safetensors",
            )
            best_loss = avg_loss


def preprocess(sample):
    in_embeds = unpackb(sample["in.tensor"]).squeeze(0)
    out_embeds = unpackb(sample["out.tensor"]).squeeze(0)
    return (
        in_embeds,
        out_embeds,
    )


if __name__ == "__main__":
    shard_count = 200
    shard_size = 1000
    total_samples = shard_count * shard_size
    max_seq_length = 512
    shuffle_buffer = 10
    batch_size = 16
    dataset = wds.DataPipeline(
        wds.SimpleShardList("/home/ubuntu/t5/shards/t5-{00000..00148}.tar"),
        wds.shuffle(100),
        wds.split_by_worker,
        wds.tarfile_to_samples(),
        wds.shuffle(shuffle_buffer),
        wds.map(preprocess),
    )

    dataloader = wds.WebLoader(dataset, num_workers=32, batch_size=batch_size)

    adapter = T5Adapter(
        in_dim=512,
        out_dim=4096,
        num_layers=16,
    )
    weights = load_file("t5adapter_resume.safetensors")
    missing_keys, unexpected_keys = adapter.load_state_dict(weights, strict=False)
    print(missing_keys, unexpected_keys)
    adapter = adapter.to("cuda", non_blocking=True)
    train(
        adapter=adapter,
        train_loader=dataloader,
        epochs=5,
        lr=1e-3,
    )
