# Inkling attention projection benchmark on M4 Max

An isolated Apple Silicon experiment with the public Inkling 2 Mini Base checkpoint. It groups the four projections that share a normalized input (query, relative, sink and gate), then materializes the split outputs contiguously. Key and value still use different inputs. No runtime patch, model files, or private prompts are included.

## What the benchmark found

With real layer 17 BF16 weights and synthetic activations, median latency fell **20–47%** across two repetitions, three input conditions, and 16/32/64/256-token batches. At 32 tokens, one example was 0.908 ms to 0.505 ms. The comparator is the faster of separate stock MLX calls using strided weight views or resident contiguous transposes for each condition. The timed path includes dispatch, synchronization and output copies. It excludes one-time packing and does not measure GPU-only time. Single-token decoding did not improve consistently.

Measurements include normal, cancellation and large-value fixtures. At least 99.978% of values matched exactly in each tested input condition when aggregated across the six projections; overall FP64-reference error was essentially unchanged. The outputs are not guaranteed bit-identical. This benchmark does not measure full-model logits, task scores, time to first token, or throughput.

A follow-up compared native splitting, compiled splitting and a Metal split that writes four contiguous outputs in one dispatch. The synthetic splits were bit-identical, but no additional 5% median gain reproduced across both seeds and shapes. The 64-token outlier did not repeat. Native splitting remains the candidate. The packed matrix would add about 28.8 MiB per layer if the original four tensors were retained as well.

## Reproduce

Use Apple Silicon and Python 3.14 with the versions in `requirements.txt`. Download the official public [Inkling 2 Mini Base snapshot at b733a3f](https://huggingface.co/thinkingmachines/Inkling-2-Mini-Base/tree/b733a3f3232b24bf3f8015d80ca16705d972d40a) separately. The benchmark reads and validates only the six projection regions (39,628,800 bytes), not the full checkpoint.

```sh
python -m pip install -r requirements.txt
OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
  python bench.py /path/to/model-00001-of-00001.safetensors --output-dir out
python split.py
SEED=779 python split.py
```

This is independent work, not a reproduction of Pathway’s AltSign or ARMOR kernels. [TensorFold’s projection dispatch](https://github.com/ashhart/TensorFold/blob/v1.4.4/zig/src/families/inkling2/metal/forward_attention_dense.zig) shows why merging key and value with the other projections would be wrong in that runtime. Any port needs comparison with TensorFold’s actual native dispatch.

## Affine 4-bit and 8-bit projections

`python quant.py /path/to/model-00001-of-00001.safetensors` uses the same six
verified weight regions, deterministically quantized with MLX affine groups of
64. The packed variant concatenates already-quantized rows, scales and biases;
it does not requantize them. Compared with six separate quantized projections
at the same precision, measured prefill latency fell **5–15% at 4-bit** and
**5–13% at 8-bit** (rounded panel ranges). The 128-token batch was included here
but was not measured in the BF16 panel.

The exact-value floor was about 63.4%/63.5% across prefill fixtures, despite at
most 0.35% relative L2 difference from the corresponding stock quantized output.
Treat the packed low-bit paths as not bit-exact. These results do not apply to a
full GGUF quant, model accuracy or a whole-model run.
