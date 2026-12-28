# Nosirov Mahmud: Project manager, and Package 5, Model size

**GitHub:** [mahmudcoding](https://github.com/mahmudcoding) · **Your folder:** [packages/5-size](../packages/5-size/) · **Course:** Lab 6's comparison of two pretrained networks, and the professor's request to fine-tune bigger sizes

**Your question:** does a bigger Whisper help Uzbek, when does it pay off, and at what cost?

As project manager you build and keep the shared pipeline working, train the shared baseline, combine everyone's results into the final model and assemble the submission. You unblock members when they are stuck, without doing their package. Package 5 is your own experiment; its brief is in [packages/5-size/README.md](../packages/5-size/README.md).

**Starting hypothesis** (write it in your own words in your README before your first run): a bigger model helps most at 1 hour; at 100 hours the gain shrinks while the cost grows about 6 times. A surprise would be Medium and Large-v3 no better than Small at 100 hours.

## By Wed 30 Dec: set up

- [ ] Rent a 48 GB RTX 6000 Ada on Vast.ai (on-demand, verified, outside China, 100 GB disk) and run `setup_gpu.sh`.
- [ ] Train your first small model (`configs/small.yaml --name small-mahmud`) and commit its result.
- [ ] Train the shared baseline (`configs/baseline.yaml`), score it on the full dev set, and upload it to Hugging Face as `mahmudnosirov/whisper-small-uz-baseline`.
- [ ] Put the baseline's link in the README and in `colab_quickstart.ipynb`, and tell the team.
- [ ] Run a one-hour session that walks everyone through the pipeline: configs, training, scoring, results files.
- [ ] Review and merge Temur's LoRA pull request.
- [ ] Confirm our presentation slot in the comments of the 4 December announcement.
- [ ] Do the [team tasks](README.md#team-tasks-for-everyone): record your 50 sentences.

## By Mon 4 Jan: experiments

- [ ] Package 5 on the same machine: untrained scores for Medium and Large-v3, then Medium and Large-v3 at 100 hours and at 1 hour, 48,000 clips each; Large-v3-turbo if time allows.
- [ ] Chart of WER against model size, one line for 1 hour and one for 100 hours, with Shoxrux's Small runs as the control.
- [ ] Work out Whisper's two conv layers with the Week 4 and 5 formulas: 80 × 3000 in, 768 × 1500 out, with their parameter counts.
- [ ] Sunday 3 Jan: read everyone's update and unblock what is stuck.

## By Fri 8 Jan, 23:59: final model and submission

- [ ] **Wed 6 Jan:** the final model: the best size, trained with the best data and transfer strategy and decoded with the better setting. Score it once on every test set (`--final`). Send it to Saidmurod for the demo.
- [ ] Write the README's contribution table and the report's introduction, shared setup, model size, final model, limitations and conclusion.
- [ ] Assemble the report (at most 10 pages, every member named with their contribution) and the slides from everyone's sections.
- [ ] Submit the code link, report, slides and demo video on Google Classroom; every other member clicks Mark as done and adds a private comment naming you.

## Week 16: present

- [ ] Open for 1 minute (the problem and the midterm result) and close for 1 minute (model size and the final model). Everyone else presents their own package.

## Be ready to answer

- Why does a bigger model help most when data is small?
- Why does a bigger model need gradient checkpointing and accumulation, and why does accumulation leave the result unchanged?
- What did the final model gain from each package, and did the gains add up?
- The [basics everyone must explain](README.md#what-everyone-must-be-able-to-explain).

**GPU:** about 13 hours on the RTX 6000 Ada: the baseline, Package 5 and the final model.
