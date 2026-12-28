# Package 3: Few-shot speaker adaptation

**Owner:** Azamat Davronov ([tasks](../../tasks/azamat-davronov.md)) · **Course:** Week 11 lecture (few-shot learning), Lab 12

**Question:** how many clips of a new voice does the model need to adapt to it?

In Lab 12 a pretrained network adapts from 1 or 5 examples per class in three ways: frozen, with only its head trained, or with everything trained at a tiny learning rate. Here the new class is a new speaker: each of us.

- **Changes:** the number of clips used to adapt (1, 5, 20) and what is adapted (nothing, the decoder, everything)
- **Stays fixed:** the speaker, their 30 test clips and the starting model
- **Hypothesis:** the error on a new voice falls with more clips, and adapting only the decoder is safer with a single clip
- **A surprise would be:** no gain at all, since USC already has 958 speakers

## Steps

1. Prepare a list of 50 Uzbek sentences that appear in no dataset's test set.
2. Every team member records all 50 on their phone by 30 December. Collect the files and check each transcript.
3. For each speaker, keep 30 clips as their test set. Adapt the shared baseline model with 1, 5 and 20 of the other clips (the shots).
4. Compare the three adaptations below, and score each speaker's 30 test clips before and after.

Week 11 classified classes the model had never seen; this adapts to a speaker it has never heard. The report says so in one line.

## Runs

| Adaptation | What is trained | Learning rate | What it shows |
|---|---|---|---|
| None | Nothing | | The starting error for this voice |
| Decoder only | The decoder | Small | Adapting the text side |
| Full | Everything | Very small, as in Lab 12 | Adapting the whole model |

## How to run

Convert each recording to 16 kHz mono WAV, for example `ffmpeg -i clip.m4a -ar 16000 -ac 1 clip.wav`, and keep the files under `data/team/` (the `data/` folder stays out of git; share the recordings through the team drive). Then make two manifests per speaker, one JSON line per clip:

```json
{"id": "speaker1_07", "speaker": "speaker1", "audio": "data/team/speaker1_07.wav", "text": "bugun havo yaxshi", "duration": 3.1}
```

The shared training script does the adaptation with a small config that starts from the baseline checkpoint:

```yaml
# packages/3-fewshot/configs/speaker1-5shot-decoder.yaml
base: ../../../configs/baseline.yaml
model: runs/baseline/best               # or the baseline's Hugging Face link from the main README
train_manifest: data/team/speaker1_5shot.jsonl
eval_manifest: data/team/speaker1_test.jsonl
freeze: ["model.encoder.*"]
batch_size: 1
budget_clips: 50                        # 10 passes over the 5 clips
learning_rate: 1.0e-5
warmup: 0.0
eval_clips: 30
eval_every: 1.0                         # score only before and after
save_checkpoints: false
results_dir: packages/3-fewshot/results
```

Report `start_wer` and `final_wer` from the results, not `best_wer`: the test clips must not choose anything. Try learning rates on one speaker first, as Lab 12 did with its tiny backbone rate, then keep them fixed for everyone. All of this fits on Colab's free T4: start from `colab_quickstart.ipynb`.

## Hand in

- [ ] Chart of WER against number of shots, for each adaptation and each speaker
- [ ] The team recordings, shared with the team
- [ ] Report section and 2 to 3 slides

GPU: about 2 hours, on a rented GPU or Colab's free T4.
