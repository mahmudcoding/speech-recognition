"""Text rules shared by training and scoring.

clean_transcript: the text the model is trained to write. USC transcripts are already
    lowercase Latin without punctuation, so this only fixes spacing.
for_scoring: applied to both the correct transcript and the model's output before
    WER and CER, so casing, punctuation, apostrophe style (' ʻ ʼ ‘ ’), script (Cyrillic
    or Latin) and digits vs spelled-out numbers don't count as errors. It is
    uzbek-text-norm v0.3.0, the normalizer behind the public Uzbek Whisper
    leaderboard, so our scores can be compared with other people's.
"""
from uzbek_text_norm import normalize_hypothesis


def clean_transcript(text: str) -> str:
    return " ".join(text.split())


def for_scoring(text: str) -> str:
    # The hypothesis preset also turns Cyrillic into Latin. On Latin text that step
    # changes nothing, so the same function serves both sides.
    return normalize_hypothesis(text)
