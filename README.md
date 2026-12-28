# Uzbek speech recognition with Whisper Small

CS412 Deep Learning final project · New Uzbekistan University · Fall 2026

This is a research project, not a product: many Uzbek speech models already exist, and what we find out is the result. We fine-tune OpenAI's Whisper Small on the ISSAI Uzbek Speech Corpus (USC) and ask **what makes fine-tuning a large pretrained speech model work for a low-resource language, and why**. At the midterm, one pass of fine-tuning took the word error rate on the USC test set from 117.7% to 20.9%. Each package answers one part of the question with a controlled experiment built on a lab from the course:

| Package | Question | Course |
|---|---|---|
| [1. How much data](packages/1-data/) | How much is pretraining worth at 1, 10 and 100 hours of speech? | Week 6, Lab 6 |
| [2. Transfer strategy](packages/2-transfer/) | Does the lecture's rule "the less data you have, the more you freeze" hold for speech? | Week 6, Lab 11 |
| [3. Few-shot speaker adaptation](packages/3-fewshot/) | How many clips of a new voice does the model need? | Week 11, Lab 12 |
| [4. Inside the Transformer](packages/4-attention/) | What do attention and decoding do on Uzbek speech? | Week 13, Lab 14 |
| [5. Model size](packages/5-size/) | Does a bigger Whisper help, when does it pay off, and at what cost? | Lab 6; the professor's request |

## How every experiment is run

Every package follows the same method, so that its result means something.

1. **Hypothesis first.** Write down the prediction, and the course claim it comes from, before running anything. A wrong prediction is a finding too.
2. **One change at a time.** Everything else stays fixed: seed 42, the training data, the number of updates, and the 1,000 dev clips used for scoring.
3. **A control.** Every result is compared with the run where nothing was changed.
4. **Know the noise.** At the midterm, the same run with three seeds ended up to 0.7 WER points apart. A difference under 1 point is not a finding unless a second seed (43) confirms it, so each package repeats its key comparison with seed 43.
5. **When, not only how much.** Every run is scored at 8 points during training, so the curves show when an effect appears.
6. **A reason.** Each result needs an explanation: from the lecture, from the error examples, or from Package 4's attention maps.
7. **Test sets choose nothing.** They are scored once, at the end.

The final model is the last experiment: the best model size, trained with the best data and transfer strategy and decoded with the better setting, tests whether their gains add up or overlap.

## Team

| Member | Part | Tasks |
|---|---|---|
| Nosirov Mahmud | Project manager: shared pipeline, baseline, Package 5 (model size), final model | [tasks](tasks/mahmud-nosirov.md) |
| Mahmudov Shoxrux Mirzo | Package 1: How much data | [tasks](tasks/shoxrux-mirzo-mahmudov.md) |
| Temur Erkinov | Package 2: Transfer strategy | [tasks](tasks/temur-erkinov.md) |
| Azamat Davronov | Package 3: Few-shot speaker adaptation | [tasks](tasks/azamat-davronov.md) |
| Xamidov Saidmurod | Package 4: Inside the Transformer, and the demo video | [tasks](tasks/saidmurod-xamidov.md) |

## What is where

| Path | What it holds |
|---|---|
| `common/` | The shared pipeline: data preparation, training, scoring, results |
| `configs/` | `baseline.yaml`, the run every package compares against, and `small.yaml`, everyone's first model |
| `packages/` | One folder per package: its brief, configs, code and results |
| `tasks/` | One file per member: their tasks, dates and what to hand in, plus the team's checkpoints |
| `results/` | Results of the shared baseline, the final model and everyone's first runs |
| `setup_gpu.sh` | Prepares a fresh rented GPU machine in one command |
| `colab_quickstart.ipynb` | The same start on Google Colab, for Packages 3 and 4 |

## Setup

**On a rented GPU** (the baseline, the final model, Packages 1, 2 and 5): rent a Linux machine with an NVIDIA GPU of 24 GB or more (RTX 4090, A40, L40S or A100; RTX 50-series cards need a newer PyTorch build) and at least 50 GB of disk. Package 5's large models need 48 GB, such as an RTX 6000 Ada. Then:

```bash
git clone https://github.com/mahmudcoding/speech-recognition
cd speech-recognition
bash setup_gpu.sh
```

It installs the Python environment with the exact versions in `uv.lock`, downloads and prepares USC (9.5 GB), and checks the GPU, printing progress as it goes. It takes about 15 to 20 minutes.

**On Google Colab** (Packages 3 and 4): open `colab_quickstart.ipynb` in Colab with a T4 GPU.

## Running and reproducing

From the repo's top folder:

```bash
uv run python common/train.py configs/baseline.yaml       # writes runs/baseline/ and results/baseline.json
uv run python common/evaluate.py --model runs/baseline/best --split dev
uv run python common/evaluate.py --model runs/baseline/best --split test --final   # once, at the end
uv run python common/results.py results                   # a folder's runs as one table
```

Every training option and its default is in the `Config` class of `common/train.py`. The ones the packages use:

| Option | What it does |
|---|---|
| `train_hours` | Train on a fixed random subset of this many hours |
| `from_scratch` | Start from random weights instead of the pretrained ones |
| `freeze` | Freeze every parameter whose name matches a pattern, such as `model.encoder.*` |
| `lr_groups` | Give the parameters that match a pattern their own learning rate |
| `gradient_checkpointing` | Recompute activations instead of storing them: slower, but needs far less GPU memory, for Medium and Large |
| `results_dir` | Also write the run's results row and curve to this folder, for git |

Each package's README lists the commands for its own results.

## Data and models

- **USC:** [issai/Uzbek_Speech_Corpus](https://huggingface.co/datasets/issai/Uzbek_Speech_Corpus), with 100,767 training, 3,783 dev and 3,837 test clips. `common/data.py` removes about 620 likely-broken training clips (0.6%).
- **Common Voice and FLEURS Uzbek:** prepared by Package 1.
- **Team recordings:** made for Package 3.
- **Trained models:** linked here once uploaded; weights are not stored in git.

## For team members

Your own tasks and dates are in [tasks/](tasks/): one file per person, with the team's checkpoints in its README.

1. Accept the GitHub invitation, then clone the repo.
2. Make your commits count as yours: run `git config user.name "Your Name"` and `git config user.email "you@example.com"` in the repo, with an email address that is on your GitHub account.
3. By 30 December, train your first model on a rented GPU and commit its result from your laptop, as [tasks/README.md](tasks/README.md#your-first-small-model) shows step by step.
4. Work in your package's folder. Changes to `common/` go through a pull request, so the shared code keeps working for everyone.
5. Commit small and often, with messages that say what changed.

## Contributions

Filled in at the end: one line per member, with a link to their commits.

## Credits

Data: ISSAI Uzbek Speech Corpus. Model: OpenAI Whisper Small. Scoring text rules: uzbek-text-norm v0.3.0. Course: CS412 Deep Learning, taught by Prof. Sejuti Rahman.
