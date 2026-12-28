# Package 5: Model size

**Owner:** Nosirov Mahmud, project manager ([tasks](../../tasks/mahmud-nosirov.md)) · **Course:** Lab 6's comparison of two pretrained networks, and the professor's request to fine-tune bigger sizes

**Question:** does a bigger Whisper help Uzbek, when does it pay off, and at what cost?

Whisper comes in several sizes of the same design: Small has 242 million weights, Medium 769 million and Large-v3 1.55 billion. Large-v3-turbo keeps Large's encoder but has only a 4-layer decoder, so comparing it with Large-v3 shows whether the decoder's size matters. Lab 6 compared two pretrained networks on accuracy, trainable parameters and training time; this does the same across Whisper's sizes.

- **Changes:** the model size, at 100 hours and at 1 hour of data
- **Stays fixed:** seed 42, Package 1's data subsets and dev clips, and 3,000 updates of 16 clips. The big models reach 16 clips by adding up 4 batches of 4; the midterm's Study 2 showed that this leaves the result unchanged.
- **Hypothesis:** a bigger model helps most at 1 hour; at 100 hours the gain shrinks while the cost grows about 6 times
- **A surprise would be:** Medium and Large-v3 no better than Small at 100 hours, which would mean data, not size, limits the result

## Steps

1. Score each size untrained on the dev set, to see how much Uzbek each already knows.
2. Fine-tune Medium and Large-v3 at 100 hours. Small's run is Package 1's run c, so it is not repeated.
3. Repeat Medium and Large-v3 at 1 hour: does a bigger model need less data?
4. If time allows, fine-tune Large-v3-turbo at 100 hours.
5. For every run, record WER, CER, trainable parameters, GPU memory, training time and transcription speed.

## Runs

| Run | Model | Data | What it shows |
|---|---|---|---|
| Control | Small, 242 M | 1 h and 100 h | Package 1's runs a and c |
| a, b | Medium, 769 M | 100 h, 1 h | One size up |
| c, d | Large-v3, 1.55 B | 100 h, 1 h | The largest Whisper |
| e (if time allows) | Large-v3-turbo, 809 M | 100 h | Whether the decoder's size matters |

## How to run

Untrained scores on the full dev set, from the repo's top folder:

```bash
uv run python common/evaluate.py --model openai/whisper-medium --split dev --name zeroshot-medium --results-dir packages/5-size/results
uv run python common/evaluate.py --model openai/whisper-large-v3 --split dev --name zeroshot-large-v3 --results-dir packages/5-size/results
```

Fine-tuning, for example Large-v3 at 100 hours:

```yaml
# packages/5-size/configs/c-large-100h.yaml
base: ../../../configs/baseline.yaml
model: openai/whisper-large-v3
budget_clips: 48000            # the same 3,000 updates as Packages 1 and 2
batch_size: 4
accumulate: 4                  # 4 batches of 4 = 16 clips per update, like every other run
gradient_checkpointing: true   # recompute activations instead of storing them: slower, far less memory
results_dir: packages/5-size/results
```

For the 1-hour runs, add `train_hours: 1`. Medium usually fits with `batch_size: 8` and `accumulate: 2`. The training log prints the peak GPU memory, so a run that comes close to the card's limit shows it early. `evaluate.py` prints its speed in clips per second.

## Hand in

- [ ] Table: size, data, untrained WER, fine-tuned WER and CER, GPU memory, training time, transcription speed
- [ ] Chart of WER against model size, one line for 1 hour and one for 100 hours
- [ ] The best run, which becomes the final model
- [ ] Report section and the closing slides

GPU: about 8 hours on a rented 48 GB RTX 6000 Ada (about $0.55 to $0.65 an hour on Vast.ai), since fully fine-tuning Large-v3 needs far more than 24 GB.
