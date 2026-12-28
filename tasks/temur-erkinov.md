# Temur Erkinov: Package 2, Transfer strategy

**GitHub:** [TemurBek01-newuu](https://github.com/TemurBek01-newuu) · **Your folder:** [packages/2-transfer](../packages/2-transfer/) · **Course:** Week 6 lecture (transfer learning), Lab 11 Problems 3 and 4, Lab 6

**Your question:** does the lecture's rule "the less data you have, the more you freeze" hold for speech?

You own this package end to end: you run the experiments, make the charts, write the report section, present it and answer the questions about it. The full brief, with configs to copy, is in [packages/2-transfer/README.md](../packages/2-transfer/README.md).

**Starting hypothesis** (rewrite it in your own words in your README before your first run): with 1 hour, freezing more beats full fine-tuning; with 100 hours, full fine-tuning wins. A surprise would be full fine-tuning winning at every size.

## By Wed 30 Dec: set up

- [ ] Do the [team tasks](README.md#team-tasks-for-everyone): accept the invitation, set your git identity, record your 50 sentences, train your first small model.
- [ ] Write your hypothesis in `packages/2-transfer/README.md` and commit it.
- [ ] Draw Whisper Small as a row of blocks (2 conv layers, 12 encoder blocks, 12 decoder blocks) and label every block Frozen, Fine-tuned or Train from scratch for each strategy, as in Lab 11 Problem 3.
- [ ] Add LoRA to `common/train.py` as a new option, for example `lora_rank`, that wraps the model with `peft`'s `LoraConfig` on the attention projections (`q_proj`, `v_proj`). Test it on a short run and check that the printed trainable weights drop to about 1%.
- [ ] Open a pull request for the LoRA change; Mahmud reviews and merges it.

## By Mon 4 Jan: experiments

- [ ] The nine runs: three strategies (text side only, freeze the early blocks, LoRA) at 1, 10 and 100 hours, 48,000 clips each, with configs in `packages/2-transfer/configs/`.
- [ ] Repeat your key comparison with seed 43 (`seed: 43` in the config).
- [ ] Chart of WER against hours of data, one line per strategy, plus Shoxrux's full fine-tuning runs as the control line. Where do the lines cross?
- [ ] Results table (`uv run python common/results.py packages/2-transfer/results`): strategy, data size, trainable weights, GPU memory, training time, WER and CER.

## By Thu 7 Jan: write up

- [ ] Report section, 1.5 pages: question, hypothesis, method, result, explanation. Send it to Mahmud.
- [ ] Two or three slides for your 2 minutes of the talk, including the labelled block drawing.

## Week 16: present

- [ ] Present for 2 minutes: the question, your hypothesis, the chart with the crossing lines, and why it came out that way.

## Be ready to answer

- Why would freezing help when data is small? Why would it hurt when data is plentiful?
- Why freeze the early encoder blocks rather than the last ones?
- What does LoRA train, and why does it need so little memory?
- Why do LoRA's new matrices get a 10 times larger learning rate, like a new head in Labs 6 and 11?
- The [basics everyone must explain](README.md#what-everyone-must-be-able-to-explain).

**Depends on:** Shoxrux's runs a to c (by 2 Jan) as your control.

**GPU:** about 5 hours on a rented RTX 4090.
