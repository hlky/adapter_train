# T5Adapter

Experiment to turn T5-small embeds into T5-XXL embeds with an adapter model.

- Dataset is precomputed T5-small and T5-XXL embeds, stored in WebDataset
- Uses [`msgpack-tensor`](https://github.com/hlky/msgpack-tensor) for tensor serialization
- With compression via `msgpack-tensor`
- Precompute script uses `ProcessPoolExecutor` to maximize compression throughput

## Adapter model

Just a bunch of `nn.Linear` and activations, first T5-small dim (512) -> T5-XXL dim (4096), rest 4096->4096.

For adapter with 16 layers weights are ~1GB in float32.

## Results

Promising, struggles with text so far.

Tested with `Flux.1-dev` (`flux1-dev-Q8_0`).

![1](result-1.png)

![2](result-2.png)

## Next steps

- More prompts, up to 199k used so far.
- Experiment further with hyperparameters, optimizer, loss function, etc.
- Stack more layers.
- Experiment further with architecture, tried LayerNorm, bottleneck, Dropout, Attention, etc. but initial results with those were not as good.
