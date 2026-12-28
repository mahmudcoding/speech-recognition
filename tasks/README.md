# Tasks

One file per person: what you own, what to do by when, and what to hand in. Tick the boxes in your own file as you go and commit the change, so the team can see where each part stands.

| Person | GitHub | Part | Task file |
|---|---|---|---|
| Nosirov Mahmud | [mahmudcoding](https://github.com/mahmudcoding) | Project manager; Package 5: Model size | [mahmud-nosirov.md](mahmud-nosirov.md) |
| Mahmudov Shoxrux Mirzo | [MrMecafano](https://github.com/MrMecafano) | Package 1: How much data | [shoxrux-mirzo-mahmudov.md](shoxrux-mirzo-mahmudov.md) |
| Temur Erkinov | [TemurBek01-newuu](https://github.com/TemurBek01-newuu) | Package 2: Transfer strategy | [temur-erkinov.md](temur-erkinov.md) |
| Azamat Davronov | [azamatdavronov1](https://github.com/azamatdavronov1) | Package 3: Few-shot speaker adaptation | [azamat-davronov.md](azamat-davronov.md) |
| Xamidov Saidmurod | [saidmurod217](https://github.com/saidmurod217) | Package 4: Inside the Transformer and demo | [saidmurod-xamidov.md](saidmurod-xamidov.md) |

## Checkpoints

| Date | What is done by then |
|---|---|
| Wed 30 Dec | The baseline is shared, everyone's recordings are collected, the extra test sets are shared, and everyone has committed a first small model |
| Mon 4 Jan | Every package has its results table and chart |
| Thu 7 Jan | Every report section and slide is with the project manager |
| Fri 8 Jan, 23:59 | Code, report, slides and demo video are submitted on Google Classroom |
| 11 to 15 Jan | The 10-minute talk and 10 minutes of questions; everyone presents |

## Team tasks, for everyone

- [ ] Accept the GitHub invitation to this repo (an email from GitHub, or github.com/notifications).
- [ ] Make your commits count as yours: in the repo, run `git config user.name "Your Name"` and `git config user.email` with an email address that is on your GitHub account.
- [ ] **By Wed 30 Dec:** record the 50 sentences Azamat sends, on your phone, half indoors and half outdoors, and send the files to Azamat.
- [ ] **By Wed 30 Dec:** train your first small model, as below, and commit its result from your own account.
- [ ] **Every Sunday** (next: 3 Jan): post three lines in the team chat: what you did, what is next, what is blocking you.
- [ ] **Fri 8 Jan, after Mahmud submits:** open the assignment on Google Classroom, click Mark as done, and add a private comment that Mahmud submitted for the group.
- [ ] **9 or 10 Jan:** rehearse the full 10-minute talk with the team, twice, with a timer.

### Your first small model

1. On [Vast.ai](https://vast.ai), add your laptop's SSH public key under Account → Keys (`cat ~/.ssh/id_ed25519.pub`; if you have none, make one with `ssh-keygen -t ed25519`).
2. Rent an RTX 4090: about $0.40 an hour, on-demand, a verified machine outside China (it must reach Hugging Face), 100 GB of disk. Connect with the `ssh -p <port> root@<host>` line Vast shows, then run:

   ```bash
   cd ~ && git clone https://github.com/mahmudcoding/speech-recognition && cd speech-recognition
   bash setup_gpu.sh                                                        # about 20 minutes
   uv run python common/train.py configs/small.yaml --name small-yourname   # about 10 minutes
   ```

3. On your laptop, in your clone of the repo, copy the result and commit it from your own account:

   ```bash
   mkdir -p results/first-runs
   scp -P <port> 'root@<host>:speech-recognition/results/first-runs/small-yourname.*' results/first-runs/
   git add results/first-runs/small-yourname.* && git commit -m "First small model" && git push
   ```

4. Destroy the instance in the Vast.ai console: a stopped one still bills for its disk. The whole thing costs about $0.30.

## What everyone must be able to explain

The 10 minutes of questions can go to anyone, so every member can explain, in their own words:

- What Whisper is: an encoder that listens to up to 30 seconds of audio, and a decoder that writes the text one word piece at a time
- How Whisper differs from the lecture's Transformer: where its layer norm sits and how it encodes positions
- What fine-tuning is, and why we compare it with training from scratch
- How WER and CER are computed, and why WER can go above 100%
- Why we choose settings on the dev set and use the test set only once
- Your own package: the lecture and lab it comes from, the hypothesis, what you changed, the result, and why it came out that way

The method every experiment follows is in the [main README](../README.md#how-every-experiment-is-run).
