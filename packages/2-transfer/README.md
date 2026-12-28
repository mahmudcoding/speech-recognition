# Package 2: Transfer strategy

**Owner:** Temur Erkinov ([tasks](../../tasks/temur-erkinov.md)) · **Course:** Week 6 lecture (transfer learning), Lab 11 Problems 3 and 4, Lab 6

**Question:** does the lecture's rule "the less data you have, the more you freeze" hold for speech?

The Week 6 lecture and the Lab 11 problems label every block of a pretrained network Frozen, Fine-tuned or Train from scratch. Whisper's encoder hears the audio and its decoder writes the text, so the question is which of them to adapt, and whether the answer depends on how much data there is.

- **Changes:** which blocks are trained, at 1, 10 and 100 hours of data
- **Stays fixed:** the model, seed 42, 3,000 updates, and Package 1's data subsets and dev clips
- **Hypothesis:** with 1 hour, freezing more beats full fine-tuning; with 100 hours, full fine-tuning wins, as the lecture's rule predicts
- **A surprise would be:** full fine-tuning winning at every size; at the midterm, freezing a whole half cost about 15 WER points

## Steps

1. Draw Whisper Small as a row of blocks (2 conv layers, 12 encoder blocks, 12 decoder blocks) and label every block for each strategy below, as in Lab 11 Problem 3.
2. Add LoRA to the shared training script with the `peft` library, which is already installed. LoRA freezes every block and trains small extra matrices inside the attention layers; give those new matrices a 10 times larger learning rate, as Labs 6 and 11 give a new head. This is the package's own code: send it as a pull request.
3. Train each strategy below at 1, 10 and 100 hours, with the same 3,000 updates and subsets as Package 1. Package 1's pretrained runs are the full fine-tuning control, so they are not repeated.
4. For every run, record its trainable parameters, GPU memory, training time, WER and CER. The training script prints and saves them.

## Runs

| Strategy | Frozen | Trained | Runs |
|---|---|---|---|
| Full fine-tuning (control) | Nothing | Everything | Package 1's runs a to c |
| Text side only | Encoder | Decoder | 1, 10 and 100 hours |
| Freeze the early blocks | Conv layers and encoder blocks 1 to 8 | Encoder blocks 9 to 12 and the decoder | 1, 10 and 100 hours |
| LoRA | Every block | LoRA matrices only, about 1% of the weights | 1, 10 and 100 hours |

## How to run

Each run is a short config in `configs/` here. `freeze` takes patterns of parameter names: `*` matches anything, `[0-7]` one digit from 0 to 7. Python counts blocks from 0, so encoder blocks 1 to 8 are layers 0 to 7:

```yaml
# packages/2-transfer/configs/early-1h.yaml
base: ../../../configs/baseline.yaml
train_hours: 1
budget_clips: 48000          # the same 3,000 updates as Package 1
freeze:
  - "model.encoder.conv*"
  - "model.encoder.embed_positions.*"
  - "model.encoder.layers.[0-7].*"
results_dir: packages/2-transfer/results
```

The text-side-only strategy uses `freeze: ["model.encoder.*"]`. A different learning rate for some parameters, such as LoRA's new matrices once they exist:

```yaml
lr_groups:
  - pattern: "*lora_*"
    learning_rate: 3.0e-4      # 10 times the base rate of 3e-5
```

Then, from the repo's top folder:

```bash
uv run python common/train.py packages/2-transfer/configs/early-1h.yaml
uv run python common/results.py packages/2-transfer/results    # every run so far, as one table
```

To see every parameter name a pattern can match:

```bash
uv run python -c "from transformers import WhisperForConditionalGeneration as W; print(*(n for n, _ in W.from_pretrained('openai/whisper-small').named_parameters()), sep='\n')"
```

## Hand in

- [ ] Drawing of Whisper's blocks, labelled for each strategy
- [ ] Chart of WER against hours of data, one line per strategy: where do the lines cross?
- [ ] Table: strategy, data size, trainable parameters, GPU memory, training time, WER and CER
- [ ] The key comparison repeated with seed 43 (`seed: 43` in the config)
- [ ] Report section and 2 to 3 slides

GPU: about 5 hours on a rented 24 GB GPU, including the second seed.
