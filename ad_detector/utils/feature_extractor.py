"""
Feature extraction utilities for audio analysis using various DSP techniques.
"""

import numpy as np
import librosa
from typing import Dict, Optional, Tuple
import logging

logger = logging.getLogger(__name__)


class FeatureExtractor:
    """Extract various audio features for analysis and matching."""
    
    def __init__(self, sample_rate: int = 22050):
        """
        Initialize FeatureExtractor.
        
        Args:
            sample_rate: Sample rate of audio
        """
        self.sample_rate = sample_rate
    
    def extract_mfcc(
        self,
        audio: np.ndarray,
        n_mfcc: int = 13,
        n_fft: int = 2048,
        hop_length: int = 512
    ) -> np.ndarray:
        """
        Extract Mel-Frequency Cepstral Coefficients (MFCC).
        
        Args:
            audio: Input audio array
            n_mfcc: Number of MFCCs to extract
            n_fft: FFT window size
            hop_length: Hop length
            
        Returns:
            MFCC features (n_mfcc, time_frames)
        """
        mfcc = librosa.feature.mfcc(
            y=audio,
            sr=self.sample_rate,
            n_mfcc=n_mfcc,
            n_fft=n_fft,
            hop_length=hop_length
        )
        return mfcc
    
    def extract_chroma(
        self,
        audio: np.ndarray,
        n_fft: int = 2048,
        hop_length: int = 512
    ) -> np.ndarray:
        """
        Extract chromagram features.
        
        Args:
            audio: Input audio array
            n_fft: FFT window size
            hop_length: Hop length
            
        Returns:
            Chroma features (12, time_frames)
        """
        chroma = librosa.feature.chroma_stft(
            y=audio,
            sr=self.sample_rate,
            n_fft=n_fft,
            hop_length=hop_length
        )
        return chroma
    
    def extract_spectral_contrast(
        self,
        audio: np.ndarray,
        n_fft: int = 2048,
        hop_length: int = 512
    ) -> np.ndarray:
        """
        Extract spectral contrast features.
        
        Args:
            audio: Input audio array
            n_fft: FFT window size
            hop_length: Hop length
            
        Returns:
            Spectral contrast features
        """
        contrast = librosa.feature.spectral_contrast(
            y=audio,
            sr=self.sample_rate,
            n_fft=n_fft,
            hop_length=hop_length
        )
        return contrast
    
    def extract_zero_crossing_rate(
        self,
        audio: np.ndarray,
        frame_length: int = 2048,
        hop_length: int = 512
    ) -> np.ndarray:
        """
        Extract zero-crossing rate.
        
        Args:
            audio: Input audio array
            frame_length: Frame length
            hop_length: Hop length
            
        Returns:
            Zero-crossing rate
        """
        zcr = librosa.feature.zero_crossing_rate(
            audio,
            frame_length=frame_length,
            hop_length=hop_length
        )
        return zcr
    
    def extract_spectral_centroid(
        self,
        audio: np.ndarray,
        n_fft: int = 2048,
        hop_length: int = 512
    ) -> np.ndarray:
        """
        Extract spectral centroid.
        
        Args:
            audio: Input audio array
            n_fft: FFT window size
            hop_length: Hop length
            
        Returns:
            Spectral centroid
        """
        centroid = librosa.feature.spectral_centroid(
            y=audio,
            sr=self.sample_rate,
            n_fft=n_fft,
            hop_length=hop_length
        )
        return centroid
    
    def extract_spectral_rolloff(
        self,
        audio: np.ndarray,
        n_fft: int = 2048,
        hop_length: int = 512,
        roll_percent: float = 0.85
    ) -> np.ndarray:
        """
        Extract spectral rolloff.
        
        Args:
            audio: Input audio array
            n_fft: FFT window size
            hop_length: Hop length
            roll_percent: Rolloff percentage
            
        Returns:
            Spectral rolloff
        """
        rolloff = librosa.feature.spectral_rolloff(
            y=audio,
            sr=self.sample_rate,
            n_fft=n_fft,
            hop_length=hop_length,
            roll_percent=roll_percent
        )
        return rolloff
    
    def extract_mel_spectrogram(
        self,
        audio: np.ndarray,
        n_fft: int = 2048,
        hop_length: int = 512,
        n_mels: int = 128
    ) -> np.ndarray:
        """
        Extract mel spectrogram.
        
        Args:
            audio: Input audio array
            n_fft: FFT window size
            hop_length: Hop length
            n_mels: Number of mel bands
            
        Returns:
            Mel spectrogram
        """
        mel_spec = librosa.feature.melspectrogram(
            y=audio,
            sr=self.sample_rate,
            n_fft=n_fft,
            hop_length=hop_length,
            n_mels=n_mels
        )
        # Convert to dB scale
        mel_spec_db = librosa.power_to_db(mel_spec, ref=np.max)
        return mel_spec_db
    
    def extract_tonnetz(
        self,
        audio: np.ndarray,
        hop_length: int = 512
    ) -> np.ndarray:
        """
        Extract tonal centroid features (tonnetz).
        
        Args:
            audio: Input audio array
            hop_length: Hop length
            
        Returns:
            Tonnetz features
        """
        tonnetz = librosa.feature.tonnetz(
            y=audio,
            sr=self.sample_rate,
            hop_length=hop_length
        )
        return tonnetz
    
    def extract_all_features(
        self,
        audio: np.ndarray,
        n_fft: int = 2048,
        hop_length: int = 512
    ) -> Dict[str, np.ndarray]:
        """
        Extract all available features.
        
        Args:
            audio: Input audio array
            n_fft: FFT window size
            hop_length: Hop length
            
        Returns:
            Dictionary of all features
        """
        features = {
            'mfcc': self.extract_mfcc(audio, n_fft=n_fft, hop_length=hop_length),
            'chroma': self.extract_chroma(audio, n_fft=n_fft, hop_length=hop_length),
            'spectral_contrast': self.extract_spectral_contrast(audio, n_fft=n_fft, hop_length=hop_length),
            'zcr': self.extract_zero_crossing_rate(audio, frame_length=n_fft, hop_length=hop_length),
            'spectral_centroid': self.extract_spectral_centroid(audio, n_fft=n_fft, hop_length=hop_length),
            'spectral_rolloff': self.extract_spectral_rolloff(audio, n_fft=n_fft, hop_length=hop_length),
            'mel_spectrogram': self.extract_mel_spectrogram(audio, n_fft=n_fft, hop_length=hop_length),
            'tonnetz': self.extract_tonnetz(audio, hop_length=hop_length)
        }
        return features
    
    def compute_feature_statistics(
        self,
        features: np.ndarray
    ) -> Dict[str, float]:
        """
        Compute statistical summary of features.
        
        Args:
            features: Feature array (n_features, time_frames)
            
        Returns:
            Dictionary of statistics
        """
        return {
            'mean': np.mean(features, axis=1),
            'std': np.std(features, axis=1),
            'median': np.median(features, axis=1),
            'min': np.min(features, axis=1),
            'max': np.max(features, axis=1),
            'q25': np.percentile(features, 25, axis=1),
            'q75': np.percentile(features, 75, axis=1)
        }
    
    def create_feature_fingerprint(
        self,
        audio: np.ndarray,
        use_delta: bool = True
    ) -> np.ndarray:
        """
        Create a comprehensive feature fingerprint for audio matching.
        
        Args:
            audio: Input audio array
            use_delta: Include delta features (first-order differences)
            
        Returns:
            Combined feature vector
        """
        # Extract primary features
        mfcc = self.extract_mfcc(audio, n_mfcc=20)
        chroma = self.extract_chroma(audio)
        contrast = self.extract_spectral_contrast(audio)
        
        # Combine features
        features = np.vstack([mfcc, chroma, contrast])
        
        # Add delta features if requested
        if use_delta:
            delta = librosa.feature.delta(features)
            delta_delta = librosa.feature.delta(features, order=2)
            features = np.vstack([features, delta, delta_delta])
        
        return features
    
    @staticmethod
    def compute_similarity(
        features1: np.ndarray,
        features2: np.ndarray,
        metric: str = 'cosine'
    ) -> float:
        """
        Compute similarity between two feature vectors.
        
        Args:
            features1: First feature vector
            features2: Second feature vector
            metric: Similarity metric ('cosine', 'euclidean', 'correlation')
            
        Returns:
            Similarity score
        """
        if metric == 'cosine':
            # Flatten features
            f1 = features1.flatten()
            f2 = features2.flatten()
            
            # Compute cosine similarity
            norm1 = np.linalg.norm(f1)
            norm2 = np.linalg.norm(f2)
            
            if norm1 == 0 or norm2 == 0:
                return 0.0
            
            similarity = np.dot(f1, f2) / (norm1 * norm2)
            return float(similarity)
        
        elif metric == 'euclidean':
            # Compute Euclidean distance (convert to similarity)
            distance = np.linalg.norm(features1 - features2)
            similarity = 1 / (1 + distance)
            return float(similarity)
        
        elif metric == 'correlation':
            # Compute correlation coefficient
            f1 = features1.flatten()
            f2 = features2.flatten()
            
            correlation = np.corrcoef(f1, f2)[0, 1]
            return float(correlation)
        
        else:
            raise ValueError(f"Unknown metric: {metric}")
