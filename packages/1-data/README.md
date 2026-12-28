# Package 1: How much data

**Owner:** Mahmudov Shoxrux Mirzo ([tasks](../../tasks/shoxrux-mirzo-mahmudov.md)) · **Course:** Week 6 lecture (transfer learning), Lab 6 Tasks 2 and 3

**Question:** how much is pretraining worth at different amounts of Uzbek speech?

Lab 6 trains the same network from scratch and fine-tuned on 10, 100 and 500 images per class, and asks for which amount pretraining helps most. Here the images become hours of speech and the network is Whisper Small.

- **Changes:** the hours of training data (1, 10, 100) and the starting weights (pretrained or random)
- **Stays fixed:** the model, seed 42, 3,000 updates and the dev clips used for scoring
- **Hypothesis:** pretraining matters most when data is small, as Lab 6 found with images
- **A surprise would be:** training from scratch catching up at 100 hours

## Steps

1. Make USC training subsets of 1 hour, 10 hours and the full set (about 100 hours), with the same dev and test sets for every run. The shared training script does this with `train_hours`.
2. Train each subset twice: from Whisper's pretrained weights, and from random weights (`from_scratch: true`). Give every run the same number of updates (`budget_clips`), so the small subsets are seen many times.
3. Download Common Voice and FLEURS Uzbek and turn them into manifests in the USC format: 16 kHz mono WAV, one JSON line per clip. Remove clips whose sentence also appears in another dataset's dev or test set, and record how many.
4. Train once on USC, Common Voice and FLEURS together, and score it on all three test sets.
5. Build a character confusion matrix for the best model, as in Lab 6 Task 3: which Uzbek letters it mixes up.

The from-scratch runs will be very poor at 1 and 10 hours. That is the expected result: the Week 6 lecture says to always compare with a model trained from scratch.

## Runs

| Run | Training data | Start | What it shows |
|---|---|---|---|
| a to c | USC 1 h, 10 h, 100 h | Pretrained | How the error falls with more data |
| d to f | USC 1 h, 10 h, 100 h | From scratch | What pretraining is worth at each size |
| g | USC, Common Voice and FLEURS | Pretrained | Whether more varied data helps |

## How to run

Each run is a short config in `configs/` here that starts from the shared baseline and lists only what it changes. Run a, for example:

```yaml
# packages/1-data/configs/a-1h-pretrained.yaml
base: ../../../configs/baseline.yaml
train_hours: 1
budget_clips: 48000          # the same 3,000 updates in every run
results_dir: packages/1-data/results
```

Run d is the same with `from_scratch: true`. Then, from the repo's top folder:

```bash
uv run python common/train.py packages/1-data/configs/a-1h-pretrained.yaml
uv run python common/results.py packages/1-data/results    # every run so far, as one table
```

A manifest line looks like this; `audio` is relative to the repo's top folder, or absolute:

```json
{"id": "cv_000123", "audio": "data/cv/clips/000123.wav", "text": "bugun havo yaxshi", "duration": 4.2}
```

Score the test sets once, at the end, with `common/evaluate.py --manifest <file> --final --results-dir packages/1-data/results`.

## Hand in

- [ ] Chart of WER against hours of data, pretrained vs from scratch
- [ ] WER and CER of run g on all three test sets
- [ ] Character confusion matrix with the most common mix-ups
- [ ] The key comparison repeated with seed 43 (`seed: 43` in the config)
- [ ] Report section and 2 to 3 slides

GPU: about 6 hours on a rented 24 GB GPU, including the second seed.
