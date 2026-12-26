# Package 2: Transfer strategy

**Owner:** *(fill in)* · **Course:** Week 6 lecture (transfer learning), Lab 11 Problems 3 and 4, Lab 6

**Question:** which of Whisper's blocks should be frozen, which fine-tuned, and at what learning rate?

The Week 6 lecture and the Lab 11 problems label every block of a pretrained network Frozen, Fine-tuned or Train from scratch. Their rule of thumb: the less data you have, the more you freeze. Whisper's encoder hears the audio and its decoder writes the text, so the question is which of them to adapt.

## Steps

1. Draw Whisper Small as a row of blocks (2 conv layers, 12 encoder blocks, 12 decoder blocks) and label every block for each run below, as in Lab 11 Problem 3.
2. Give pretrained blocks a small learning rate and anything newly added a 10 times larger one, as Labs 6 and 11 do (`lr_groups` in the shared script).
3. Add LoRA to the shared training script with the `peft` library, which is already installed. LoRA freezes every block and trains small extra matrices inside the attention layers. This is the package's own code: send it as a pull request.
4. Train each run on the full USC set with the shared baseline settings otherwise, and count its trainable parameters. The training script prints and saves them.

## Runs

| Run | Frozen | Fine-tuned | What it shows |
|---|---|---|---|
| a | Nothing | Everything (the shared baseline) | Full fine-tuning |
| b | Encoder | Decoder | Adapting only the text side |
| c | Conv layers and encoder blocks 1 to 8 | Encoder blocks 9 to 12 and the decoder | The lecture's "freeze the early blocks" |
| d | Every block | LoRA matrices only, about 1% of the weights | Parameter-efficient fine-tuning |

## How to run

`freeze` takes patterns of parameter names: `*` matches anything, `[0-7]` one digit from 0 to 7. Python counts blocks from 0, so encoder blocks 1 to 8 are layers 0 to 7:

```yaml
# packages/2-transfer/configs/c-freeze-early.yaml
base: ../../../configs/baseline.yaml
freeze:
  - "model.encoder.conv*"
  - "model.encoder.embed_positions.*"
  - "model.encoder.layers.[0-7].*"
results_dir: packages/2-transfer/results
```

Run b uses `freeze: ["model.encoder.*"]`. A different learning rate for some parameters, for example LoRA's new matrices once they exist:

```yaml
lr_groups:
  - pattern: "*lora_*"
    learning_rate: 3.0e-4      # 10 times the base rate of 3e-5
```

Then, from the repo's top folder:

```bash
uv run python common/train.py packages/2-transfer/configs/c-freeze-early.yaml
uv run python common/results.py packages/2-transfer/results    # every run so far, as one table
```

To see every parameter name a pattern can match:

```bash
uv run python -c "from transformers import WhisperForConditionalGeneration as W; print(*(n for n, _ in W.from_pretrained('openai/whisper-small').named_parameters()), sep='\n')"
```

## Hand in

- [ ] Drawing of Whisper's blocks, labelled for each run
- [ ] Table: run, trainable parameters, GPU memory, training time, WER and CER
- [ ] Report section and 2 to 3 slides

GPU: about 4 hours on a rented 24 GB GPU.
