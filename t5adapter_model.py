import torch
import torch.nn as nn
from transformers import T5EncoderModel


class T5Adapter(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, num_layers: int):
        super().__init__()
        layers = [
            nn.Linear(in_dim, out_dim),
            nn.ReLU(),
        ]
        for _ in range(num_layers):
            layers.append(nn.Linear(out_dim, out_dim))
            layers.append(nn.ReLU())
        layers = layers[:-1]
        self.layers = nn.ModuleList(layers)

    def forward(self, embeds: torch.Tensor):
        for layer in self.layers:
            embeds = layer.forward(embeds)
        return embeds


class T5EncoderWithAdapter(nn.Module):
    def __init__(self, adapter: T5Adapter, model: T5EncoderModel):
        super().__init__()
        self.adapter = adapter
        self.model = model
        self.dtype = self.model.dtype

    @torch.no_grad()
    def forward(self, input_ids: torch.Tensor, **kwargs):
        embeds = self.model.forward(input_ids.to(self.model.device)).last_hidden_state
        embeds = self.adapter.forward(embeds.float())
        return [embeds.to(self.model.dtype)]
