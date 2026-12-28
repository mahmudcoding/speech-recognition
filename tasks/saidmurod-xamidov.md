# Xamidov Saidmurod: Package 4, Inside the Transformer and demo

**GitHub:** [saidmurod217](https://github.com/saidmurod217) · **Your folder:** [packages/4-attention](../packages/4-attention/) · **Course:** Week 13 lecture (Transformers), Lab 14

**Your question:** what do Whisper's attention and decoding do on Uzbek speech, and how does fine-tuning change them?

You own this package end to end: you make the plots, run the comparisons, write the report section, present it and answer the questions about it. You also make the demo video. The full brief is in [packages/4-attention/README.md](../packages/4-attention/README.md). Lab 14's `translate()` and `plot_cross_attention()` are your templates: the same plots, with audio time in place of French words.

**Starting hypothesis** (rewrite it in your own words in your README before your first run): fine-tuning makes each written word line up with its own stretch of audio, and Uzbek words need more word pieces than English ones. A surprise would be the attention barely changing while the error falls.

## By Wed 30 Dec: set up

- [ ] Do the [team tasks](README.md#team-tasks-for-everyone): accept the invitation, set your git identity, record your 50 sentences, train your first small model.
- [ ] Write your hypothesis in `packages/4-attention/README.md` and commit it.
- [ ] Open `colab_quickstart.ipynb` in Colab and get one clip transcribed.
- [ ] Step-by-step decoding printout for one Uzbek clip with the original Whisper Small: each step's word piece, its probability, and where its cross-attention looks in the audio.
- [ ] Tokens per word: how many word pieces an average Uzbek word needs, compared with an English word.

## By Mon 4 Jan: experiments

- [ ] Cross-attention heatmaps (word pieces against audio time), original Whisper vs the shared baseline (Mahmud shares it by 30 Dec).
- [ ] Several attention heads side by side, as Lab 14 does.
- [ ] Greedy vs beam search of size 5 on the dev set, with the commands in your package README: WER, CER and seconds per minute of audio. `evaluate.py` prints clips per second; the dev manifest gives each clip's duration.

## By Thu 7 Jan: write up and demo

- [ ] Demo video of at most 3 minutes: the final model transcribing Uzbek speech live. Mahmud has the final model ready by Wed 6 Jan; if it is late, record with the baseline.
- [ ] Report section, 1.5 pages: question, hypothesis, method, result, explanation. Send it to Mahmud.
- [ ] Two or three slides for your 2 minutes of the talk, with a short clip from the demo.

## Week 16: present

- [ ] Present for 2 minutes: the question, your hypothesis, the heatmaps before and after, and the demo clip.

## Be ready to answer

- What do the query, key and value mean in cross-attention, and where does each come from in Whisper?
- Why is the decoder's self-attention masked, and the encoder's not?
- What does beam search do that greedy decoding does not, and what does it cost?
- Why do Uzbek words split into more pieces, and how could that affect the errors?
- The [basics everyone must explain](README.md#what-everyone-must-be-able-to-explain).

**Depends on:** the shared baseline (by 30 Dec) and the final model (by 6 Jan).

**GPU:** about 2 hours; Colab's free T4 is enough (start from `colab_quickstart.ipynb`).
