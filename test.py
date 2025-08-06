import torch
from diffusers import FluxPipeline, FluxTransformer2DModel, GGUFQuantizationConfig
from safetensors.torch import load_file
from t5adapter_model import T5Adapter, T5EncoderModel, T5EncoderWithAdapter


t5_small = (
    T5EncoderModel.from_pretrained(
        "google/t5-v1_1-small",
        torch_dtype=torch.bfloat16,
        cache_dir="/home/ubuntu/models",
    )
    .to("cuda", non_blocking=True)
    .eval()
)

adapter = T5Adapter(
    in_dim=512,
    out_dim=4096,
    num_layers=16,
)
weights = load_file("t5adapter_final.safetensors")
adapter.load_state_dict(weights)
adapter = adapter.to("cuda", non_blocking=True)

t5_text_encoder = T5EncoderWithAdapter(adapter=adapter, model=t5_small)

ckpt_path = (
    "https://huggingface.co/city96/FLUX.1-dev-gguf/blob/main/flux1-dev-Q8_0.gguf"
)
transformer = FluxTransformer2DModel.from_single_file(
    ckpt_path,
    quantization_config=GGUFQuantizationConfig(compute_dtype=torch.bfloat16),
    torch_dtype=torch.bfloat16,
    cache_dir="/home/ubuntu/models",
    config="camenduru/FLUX.1-dev-diffusers",
    subfolder="transformer",
)
pipe = FluxPipeline.from_pretrained(
    "camenduru/FLUX.1-dev-diffusers",
    transformer=transformer,
    torch_dtype=torch.bfloat16,
    cache_dir="/home/ubuntu/models",
)
del pipe.text_encoder_2
pipe.text_encoder_2 = t5_text_encoder
pipe = pipe.to("cuda")
prompt = "A frog holding a sign that says hello world"
image = pipe(prompt, generator=torch.Generator("cuda").manual_seed(69)).images[0]
image.save("flux-t5-adapter.png")
