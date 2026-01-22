"""
Audio processing utilities for loading, preprocessing, and manipulating audio files.
"""

import numpy as np
import librosa
import soundfile as sf
from pathlib import Path
from typing import Tuple, Optional, Union
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class AudioProcessor:
    """Handle audio file loading, preprocessing, and basic operations."""
    
    def __init__(self, sample_rate: int = 22050):
        """
        Initialize AudioProcessor.
        
        Args:
            sample_rate: Target sample rate for audio processing
        """
        self.sample_rate = sample_rate
    
    def load_audio(
        self, 
        file_path: Union[str, Path], 
        offset: float = 0.0,
        duration: Optional[float] = None,
        mono: bool = True
    ) -> Tuple[np.ndarray, int]:
        """
        Load audio file with optional offset and duration.
        
        Args:
            file_path: Path to audio file
            offset: Start time in seconds
            duration: Duration to load in seconds (None = full file)
            mono: Convert to mono if True
            
        Returns:
            Tuple of (audio_data, sample_rate)
        """
        try:
            logger.info(f"Loading audio from: {file_path}")
            audio, sr = librosa.load(
                file_path,
                sr=self.sample_rate,
                offset=offset,
                duration=duration,
                mono=mono
            )
            logger.info(f"Loaded audio: {len(audio)/sr:.2f}s @ {sr}Hz")
            return audio, sr
        except Exception as e:
            logger.error(f"Error loading audio: {e}")
            raise
    
    def normalize_audio(self, audio: np.ndarray) -> np.ndarray:
        """
        Normalize audio to [-1, 1] range.
        
        Args:
            audio: Input audio array
            
        Returns:
            Normalized audio array
        """
        max_val = np.max(np.abs(audio))
        if max_val > 0:
            return audio / max_val
        return audio
    
    def apply_preemphasis(self, audio: np.ndarray, coef: float = 0.97) -> np.ndarray:
        """
        Apply pre-emphasis filter to amplify high frequencies.
        
        Args:
            audio: Input audio array
            coef: Pre-emphasis coefficient
            
        Returns:
            Pre-emphasized audio
        """
        return np.append(audio[0], audio[1:] - coef * audio[:-1])
    
    def remove_silence(
        self, 
        audio: np.ndarray, 
        top_db: int = 30,
        frame_length: int = 2048,
        hop_length: int = 512
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Remove silent parts from audio.
        
        Args:
            audio: Input audio array
            top_db: Threshold (in dB) below reference to consider as silence
            frame_length: Frame length for analysis
            hop_length: Hop length for analysis
            
        Returns:
            Tuple of (trimmed_audio, indices)
        """
        # Get intervals of non-silent regions
        intervals = librosa.effects.split(
            audio,
            top_db=top_db,
            frame_length=frame_length,
            hop_length=hop_length
        )
        
        # Concatenate non-silent regions
        if len(intervals) > 0:
            trimmed = np.concatenate([audio[start:end] for start, end in intervals])
            return trimmed, intervals
        
        return audio, np.array([[0, len(audio)]])
    
    def segment_audio(
        self,
        audio: np.ndarray,
        segment_duration: float,
        overlap: float = 0.0
    ) -> list:
        """
        Segment audio into overlapping windows.
        
        Args:
            audio: Input audio array
            segment_duration: Duration of each segment in seconds
            overlap: Overlap between segments (0.0 to 1.0)
            
        Returns:
            List of audio segments with their start times
        """
        segment_length = int(segment_duration * self.sample_rate)
        hop_length = int(segment_length * (1 - overlap))
        
        segments = []
        for start in range(0, len(audio) - segment_length + 1, hop_length):
            end = start + segment_length
            segment = audio[start:end]
            start_time = start / self.sample_rate
            segments.append({
                'audio': segment,
                'start_time': start_time,
                'end_time': (start + segment_length) / self.sample_rate,
                'duration': segment_duration
            })
        
        return segments
    
    def compute_energy(self, audio: np.ndarray, frame_length: int = 2048) -> np.ndarray:
        """
        Compute short-time energy of audio signal.
        
        Args:
            audio: Input audio array
            frame_length: Frame length for energy computation
            
        Returns:
            Energy values
        """
        # Pad audio to ensure it's divisible by frame_length
        pad_length = frame_length - (len(audio) % frame_length)
        padded = np.pad(audio, (0, pad_length), mode='constant')
        
        # Reshape and compute energy
        frames = padded.reshape(-1, frame_length)
        energy = np.sum(frames ** 2, axis=1)
        
        return energy
    
    def apply_bandpass_filter(
        self,
        audio: np.ndarray,
        low_freq: float = 300,
        high_freq: float = 3400
    ) -> np.ndarray:
        """
        Apply bandpass filter (useful for speech frequency range).
        
        Args:
            audio: Input audio array
            low_freq: Low cutoff frequency in Hz
            high_freq: High cutoff frequency in Hz
            
        Returns:
            Filtered audio
        """
        # Use librosa's bandpass filter via STFT
        stft = librosa.stft(audio)
        freqs = librosa.fft_frequencies(sr=self.sample_rate)
        
        # Create frequency mask
        mask = (freqs >= low_freq) & (freqs <= high_freq)
        stft[~mask, :] = 0
        
        # Inverse STFT
        filtered = librosa.istft(stft)
        
        return filtered
    
    def save_audio(
        self,
        audio: np.ndarray,
        file_path: Union[str, Path],
        sample_rate: Optional[int] = None
    ) -> None:
        """
        Save audio to file.
        
        Args:
            audio: Audio array to save
            file_path: Output file path
            sample_rate: Sample rate (uses instance default if None)
        """
        sr = sample_rate or self.sample_rate
        try:
            sf.write(file_path, audio, sr)
            logger.info(f"Saved audio to: {file_path}")
        except Exception as e:
            logger.error(f"Error saving audio: {e}")
            raise
    
    def get_audio_duration(self, file_path: Union[str, Path]) -> float:
        """
        Get duration of audio file without loading it fully.
        
        Args:
            file_path: Path to audio file
            
        Returns:
            Duration in seconds
        """
        try:
            duration = librosa.get_duration(path=file_path)
            return duration
        except Exception as e:
            logger.error(f"Error getting duration: {e}")
            raise
    
    @staticmethod
    def convert_to_mono(audio: np.ndarray) -> np.ndarray:
        """
        Convert stereo audio to mono.
        
        Args:
            audio: Input audio (channels, samples) or (samples,)
            
        Returns:
            Mono audio
        """
        if audio.ndim == 2:
            return np.mean(audio, axis=0)
        return audio
    
    @staticmethod
    def resample_audio(
        audio: np.ndarray,
        orig_sr: int,
        target_sr: int
    ) -> np.ndarray:
        """
        Resample audio to target sample rate.
        
        Args:
            audio: Input audio
            orig_sr: Original sample rate
            target_sr: Target sample rate
            
        Returns:
            Resampled audio
        """
        if orig_sr == target_sr:
            return audio
        
        return librosa.resample(audio, orig_sr=orig_sr, target_sr=target_sr)
