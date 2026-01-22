"""
Advertisement Detection System for Radio Broadcasts

This package provides tools for automatically detecting advertisement occurrences
in long radio broadcast recordings using digital signal processing techniques.
"""

__version__ = "1.0.0"
__author__ = "Radio Ad Detection Team"

from .core.fingerprint import AudioFingerprinter
from .core.detector import AdDetector
from .core.matcher import AudioMatcher

__all__ = [
    'AudioFingerprinter',
    'AdDetector',
    'AudioMatcher',
]
