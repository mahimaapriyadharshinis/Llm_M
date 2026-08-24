"""
Builds a small instruction-tuning (SFT) dataset from the Tiny Shakespeare corpus
itself, so no external dataset is needed. The corpus is already formatted as
`CHARACTER:\\n<dialogue lines>\\n\\n` blocks -- this module parses those blocks and
turns them into (prompt, response) pairs for a "speak in character" instruction task:

    prompt:   "DIRECTOR:\nSpeak as ROMEO.\n\n"
    response: "ROMEO:\nBut soft, what light through yonder window breaks?\n\n"

The "DIRECTOR:" framing is a synthetic instruction-giver role, not a character
that appears in the source text. Deliberately built only from letters, spaces,
colons, and newlines -- characters that already exist in every tokenizer's
vocabulary regardless of which tokenizer the base model was trained with, so
this works whether the base checkpoint used the char, word, or BPE tokenizer.
"""
import random
import re
from typing import List, Tuple

# A character name line: starts with an uppercase letter, contains only letters/
# spaces/periods/apostrophes, ends with a colon. Deliberately conservative so
# scene/act headers ("SCENE I. Rome.") and mid-dialogue lines don't get mistaken
# for a speaker label.
_SPEAKER_RE = re.compile(r"^[A-Z][A-Za-z .']{0,28}:$")


def parse_dialogue_blocks(text: str) -> List[Tuple[str, str]]:
    """
    Parses `CHARACTER:\\n<lines>` blocks out of Tiny-Shakespeare-formatted text.
    Returns a list of (character_name, dialogue_text) pairs. dialogue_text may
    span multiple lines (joined with spaces) for a single speaker turn.
    """
    lines = text.split("\n")
    blocks: List[Tuple[str, str]] = []

    current_speaker = None
    current_lines: List[str] = []

    def flush():
        if current_speaker is not None and current_lines:
            dialogue = " ".join(line.strip() for line in current_lines if line.strip())
            if dialogue:
                blocks.append((current_speaker, dialogue))

    for raw_line in lines:
        line = raw_line.strip()
        if not line:
            flush()
            current_speaker = None
            current_lines = []
            continue

        if _SPEAKER_RE.match(line) and not current_lines:
            flush()
            current_speaker = line[:-1]  # drop trailing ':'
            current_lines = []
        else:
            current_lines.append(line)

    flush()
    return blocks


def build_instruction_examples(
    blocks: List[Tuple[str, str]],
    max_examples: int = 4000,
    min_words: int = 3,
    max_words: int = 40,
    seed: int = 0,
) -> List[Tuple[str, str]]:
    """
    Converts (character, dialogue) blocks into (prompt, response) instruction pairs
    for the "speak as this character" task. Filters out very short (uninformative)
    and very long (unwieldy for a small demo model's block_size) lines.
    """
    candidates = [
        (speaker, dialogue) for speaker, dialogue in blocks
        if min_words <= len(dialogue.split()) <= max_words
    ]
    rng = random.Random(seed)
    rng.shuffle(candidates)
    candidates = candidates[:max_examples]

    examples = []
    for speaker, dialogue in candidates:
        prompt = f"DIRECTOR:\nSpeak as {speaker.upper()}.\n\n"
        response = f"{speaker.upper()}:\n{dialogue}\n\n"
        examples.append((prompt, response))
    return examples


if __name__ == "__main__":
    from src.config import DATASET_PATH

    with open(DATASET_PATH, "r", encoding="utf-8") as f:
        text = f.read()

    blocks = parse_dialogue_blocks(text)
    examples = build_instruction_examples(blocks)

    speakers = {s for s, _ in blocks}
    print(f"Parsed {len(blocks)} dialogue blocks from {len(speakers)} distinct speakers.")
    print(f"Built {len(examples)} instruction examples after filtering.")
    print("\n--- Sample examples ---")
    for prompt, response in examples[:3]:
        print(f"[PROMPT]\n{prompt}[RESPONSE]\n{response}")
