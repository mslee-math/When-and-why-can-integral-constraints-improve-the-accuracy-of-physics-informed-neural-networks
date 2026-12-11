"""Learning-rate schedule for the Adam stages in Sections 4.1, 4.3 and 4.4."""

import math


def cosine_lr(index, updates, start, end):
    """Cosine schedule with the requested rates on the first and last updates."""
    k = min(index, updates - 1)
    return end + 0.5 * (start - end) * (1 + math.cos(math.pi * k / (updates - 1)))
