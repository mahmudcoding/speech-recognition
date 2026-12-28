# Azamat Davronov: Package 3, Few-shot speaker adaptation

**GitHub:** [azamatdavronov1](https://github.com/azamatdavronov1) · **Your folder:** [packages/3-fewshot](../packages/3-fewshot/) · **Course:** Week 11 lecture (few-shot learning), Lab 12

**Your question:** how many clips of a new voice does the model need to adapt to it?

You own this package end to end: you run the experiments, make the charts, write the report section, present it and answer the questions about it. The full brief, with a config to copy, is in [packages/3-fewshot/README.md](../packages/3-fewshot/README.md). You also collect the whole team's recordings, so your first task comes first for everyone.

**Starting hypothesis** (rewrite it in your own words in your README before your first run): the error on a new voice falls with more clips, and adapting only the decoder is safer with a single clip. A surprise would be no gain at all, since USC already has 958 speakers.

## By Wed 30 Dec: set up

- [ ] **Tue 29 Dec, morning:** send the team a list of 50 Uzbek sentences that appear in no dataset's test set, and how to record them: on the phone, half indoors and half outdoors, one sentence per file, named `name_01` to `name_50`.
- [ ] Do the [team tasks](README.md#team-tasks-for-everyone): accept the invitation, set your git identity, record your own 50 sentences, train your first small model.
- [ ] Write your hypothesis in `packages/3-fewshot/README.md` and commit it.
- [ ] **Wed 30 Dec:** collect all five people's recordings, convert them to 16 kHz mono WAV (`ffmpeg -i clip.m4a -ar 16000 -ac 1 clip.wav`), and check every transcript against what was actually said.
- [ ] For each speaker, make the manifests: 30 test clips, and adaptation sets of 1, 5 and 20 of the other clips.
- [ ] Share the recordings with the team through the team drive (they stay out of git).

## By Mon 4 Jan: experiments

- [ ] Start from the shared baseline (Mahmud shares it by 30 Dec). Until then, practise on the original Whisper Small.
- [ ] Choose learning rates on one speaker first, as Lab 12 did with its tiny backbone rate, then keep them fixed for everyone.
- [ ] For each speaker: score the 30 test clips before adapting, then adapt with 1, 5 and 20 clips, decoder only and full, and score again.
- [ ] Report `start_wer` and `final_wer`, never `best_wer`: the test clips must not choose anything.
- [ ] Chart of WER against number of clips, for each adaptation and each speaker.

## By Thu 7 Jan: write up

- [ ] Report section, 1.5 pages: question, hypothesis, method, result, explanation. Say in one line that Week 11 classified unseen classes, while this adapts to an unseen speaker. Send it to Mahmud.
- [ ] Two or three slides for your 2 minutes of the talk.

## Week 16: present

- [ ] Present for 2 minutes: the question, your hypothesis, the chart, and why it came out that way.

## Be ready to answer

- How is adapting to one speaker like few-shot learning, and how is it different?
- Why might adapting everything with a single clip make the model worse? (Overfitting.)
- Why must the 30 test clips never choose the learning rate or the number of passes?
- The [basics everyone must explain](README.md#what-everyone-must-be-able-to-explain).

**Depends on:** everyone's recordings (by 30 Dec) and the shared baseline (by 30 Dec).

**GPU:** about 2 hours; Colab's free T4 is enough (start from `colab_quickstart.ipynb`).
