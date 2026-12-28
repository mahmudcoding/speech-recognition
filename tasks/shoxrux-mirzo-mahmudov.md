# Mahmudov Shoxrux Mirzo: Package 1, How much data

**GitHub:** [MrMecafano](https://github.com/MrMecafano) · **Your folder:** [packages/1-data](../packages/1-data/) · **Course:** Week 6 lecture (transfer learning), Lab 6 Tasks 2 and 3

**Your question:** how much is pretraining worth at different amounts of Uzbek speech?

You own this package end to end: you run the experiments, make the charts, write the report section, present it and answer the questions about it. The full brief, with configs to copy, is in [packages/1-data/README.md](../packages/1-data/README.md). Your runs a to c are also the control for Packages 2 and 5, so they come first.

**Starting hypothesis** (rewrite it in your own words in your README before your first run): pretraining matters most when data is small, as Lab 6 found with images. A surprise would be training from scratch catching up at 100 hours.

## By Wed 30 Dec: set up

- [ ] Do the [team tasks](README.md#team-tasks-for-everyone): accept the invitation, set your git identity, record your 50 sentences, train your first small model.
- [ ] Write your hypothesis in `packages/1-data/README.md` and commit it.
- [ ] Write the six configs for runs a to f in `packages/1-data/configs/`: 1, 10 and 100 hours, pretrained and from scratch, 48,000 clips each.
- [ ] Download Common Voice Uzbek and FLEURS Uzbek, convert them to 16 kHz mono WAV, and write their manifests (train, dev, test).
- [ ] Check for overlap: the same sentence or recording in one dataset's training set and another's dev or test set. Remove those clips from training and count them.
- [ ] Share the Common Voice and FLEURS test manifests with the team.

## By Mon 4 Jan: experiments

- [ ] Runs a to c (pretrained, 1, 10 and 100 hours) by **Sat 2 Jan**, and tell Temur and Mahmud: they are the control for their packages.
- [ ] Runs d to f (from scratch).
- [ ] Run g: USC, Common Voice and FLEURS together, scored on all three test sets.
- [ ] Repeat your key comparison with seed 43 (`seed: 43` in the config).
- [ ] Chart of WER against hours of data, pretrained vs from scratch, and the results table (`uv run python common/results.py packages/1-data/results`).

## By Thu 7 Jan: write up

- [ ] Character confusion matrix for the best model, as in Lab 6 Task 3: which Uzbek letters it mixes up.
- [ ] Report section, 1.5 pages: question, hypothesis, method, result, explanation. Send it to Mahmud.
- [ ] Two or three slides for your 2 minutes of the talk.

## Week 16: present

- [ ] Present for 2 minutes: the question, your hypothesis, the chart, and why it came out that way.

## Be ready to answer

- Why does a pretrained model need so much less data than one trained from scratch?
- Why give every run the same number of updates, even though the subsets differ in size?
- Is a difference between two of your runs real, or just noise? (Your seed 43 run answers this.)
- Does adding Common Voice and FLEURS help on USC, or only on their own test sets? (Run g answers this.)
- The [basics everyone must explain](README.md#what-everyone-must-be-able-to-explain).

**GPU:** about 6 hours on a rented RTX 4090.
