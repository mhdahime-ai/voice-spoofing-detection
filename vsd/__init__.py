"""Voice Spoofing Detection (VSD) — generalisation-focused anti-spoofing toolkit.

Label convention used everywhere in this package:
    1 = bona fide (genuine human speech), 0 = spoof.
    Higher score = more likely bona fide (ASVspoof convention).
"""

SAMPLE_RATE = 16_000
DEFAULT_NUM_SAMPLES = 64_600  # ~4.04 s, the standard AASIST input length

__version__ = "0.2.0"
