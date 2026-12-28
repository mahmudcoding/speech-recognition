# Package 4: Inside the Transformer and demo

**Owner:** Xamidov Saidmurod ([tasks](../../tasks/saidmurod-xamidov.md)) · **Course:** Week 13 lecture (Transformers), Lab 14

**Question:** what do Whisper's attention and decoding do on Uzbek speech, and how does fine-tuning change them?

Lab 14 trains a small translation Transformer and prints, at every decoding step, which French word the decoder looks at. Whisper is the same encoder–decoder design, so the same plots work on speech, with audio time in place of French words.

- **Changes:** the model (original or fine-tuned) and the decoding (greedy or beam search)
- **Stays fixed:** the same clips in every comparison
- **Hypothesis:** fine-tuning makes each written word line up with its own stretch of audio, and Uzbek words need more word pieces than English ones
- **A surprise would be:** the attention barely changing while the error falls

## Steps

1. Step-by-step decoding: for one Uzbek clip, print each step's word piece, its probability and where its cross-attention looks in the audio, like `translate()` in Lab 14.
2. Cross-attention heatmaps: word pieces against audio time, for the original Whisper and for our fine-tuned model.
3. Heads: plot several attention heads side by side, as Lab 14 does to show that each head learns a different pattern.
4. Tokens: measure how many word pieces an average Uzbek word needs compared with an English word, Lab 14's vocabulary lesson.
5. Greedy vs beam search of size 5: WER, CER and speed.
6. Demo: record a video of at most 3 minutes of the final model transcribing Uzbek speech live.

## How to run

Greedy vs beam search, from the repo's top folder:

```bash
uv run python common/evaluate.py --model runs/baseline/best --split dev --num-beams 1 --name greedy --results-dir packages/4-attention/results
uv run python common/evaluate.py --model runs/baseline/best --split dev --num-beams 5 --name beam5 --results-dir packages/4-attention/results
```

Cross-attention: `model.generate(..., return_dict_in_generate=True, output_attentions=True)` also returns `cross_attentions`. It holds one entry per generated token, with each decoder block's weights over the 1,500 audio frames, one frame per 20 ms. Lab 14's `translate()` and `plot_cross_attention()` are the template.

Tokens: `processor.tokenizer(word, add_special_tokens=False).input_ids` gives one word's pieces.

All of this fits on Colab's free T4: start from `colab_quickstart.ipynb`.

## Hand in

- [ ] Decoding printout and cross-attention heatmaps, before and after fine-tuning
- [ ] Head plots and the tokens-per-word numbers
- [ ] Table: greedy vs beam search, WER, CER, seconds per minute of audio
- [ ] The demo video
- [ ] Report section and 2 to 3 slides

GPU: about 2 hours, on a rented GPU or Colab's free T4.
