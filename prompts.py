"""
Shared prompts and label mappings for TweetEval emotion classification.

Instruction format adapted from the course generation and fine-tuning code.
"""

LABEL_NAMES = ["anger", "joy", "optimism", "sadness"]
LABEL_TO_LETTER = {0: "A", 1: "B", 2: "C", 3: "D"}
LETTER_TO_LABEL = {letter: label for label, letter in LABEL_TO_LETTER.items()}

INSTRUCTION = """Classify the emotion expressed in the following text.

Choose one category:
(A) anger
(B) joy
(C) optimism
(D) sadness

Respond with only the letter A, B, C, or D."""

import random

def build_instruction(examples=None, instruction=INSTRUCTION):
    """
    Build a zero-shot or few-shot instruction.
    """
    if not examples:
        return instruction

    prompt = instruction + "\n\nHere are some examples:\n"

    for text, label in examples:
        letter = LABEL_TO_LETTER[label]
        prompt += f"\nInput: {text}\nAnswer: {letter}\n"

    return prompt

def select_examples(training_set, examples_per_class=1, seed=13, shuffle=False):
    training_set = list(training_set)
    candidates_by_class = []

    for label in range(len(LABEL_NAMES)):
        candidates = [
            (text, example_label)
            for text, example_label in training_set
            if example_label == label
        ]

        random.Random(seed + label).shuffle(candidates)
        candidates_by_class.append(candidates)

    # First one example per class, then a second per class, and so on
    examples = [
        candidates_by_class[label][i]
        for i in range(examples_per_class)
        for label in range(len(LABEL_NAMES))
    ]

    if shuffle:
        random.Random(seed).shuffle(examples)

    return examples
