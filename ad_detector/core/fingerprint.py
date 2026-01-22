"""
Audio fingerprinting module for creating unique signatures of audio segments.
"""

import numpy as np
import hashlib
from typing import List, Dict, Tuple, Optional
import logging
from ..utils.feature_extractor import FeatureExtractor
from ..utils.audio_processor import AudioProcessor

logger = logging.getLogger(__name__)


class AudioFingerprinter:
    """Create and manage audio fingerprints for advertisement detection."""
    
    def __init__(self, sample_rate: int = 22050):
        """
        Initialize AudioFingerprinter.
        
        Args:
            sample_rate: Sample rate for audio processing
        """
        self.sample_rate = sample_rate
        self.feature_extractor = FeatureExtractor(sample_rate)
        self.audio_processor = AudioProcessor(sample_rate)
    
    def create_fingerprint(
        self,
        audio: np.ndarray,
        method: str = 'spectral_hash'
    ) -> Dict:
        """
        Create fingerprint for audio segment.
        
        Args:
            audio: Input audio array
            method: Fingerprinting method ('spectral_hash', 'peak_constellation', 'mfcc_hash')
            
        Returns:
            Dictionary containing fingerprint data
        """
        if method == 'spectral_hash':
            return self._create_spectral_hash(audio)
        elif method == 'peak_constellation':
            return self._create_peak_constellation(audio)
        elif method == 'mfcc_hash':
            return self._create_mfcc_hash(audio)
        else:
            raise ValueError(f"Unknown fingerprinting method: {method}")
    
    def _create_spectral_hash(self, audio: np.ndarray) -> Dict:
        """
        Create fingerprint based on spectral features.
        
        Args:
            audio: Input audio array
            
        Returns:
            Fingerprint dictionary
        """
        # Extract mel spectrogram
        mel_spec = self.feature_extractor.extract_mel_spectrogram(
            audio,
            n_fft=2048,
            hop_length=512,
            n_mels=128
        )
        
        # Compute spectral peaks
        peaks = self._find_spectral_peaks(mel_spec)
        
        # Create hash from peak locations
        hash_value = self._hash_peaks(peaks)
        
        return {
            'method': 'spectral_hash',
            'hash': hash_value,
            'peaks': peaks,
            'mel_spectrogram': mel_spec,
            'duration': len(audio) / self.sample_rate
        }
    
    def _create_peak_constellation(self, audio: np.ndarray) -> Dict:
        """
        Create constellation map of spectral peaks (Shazam-like approach).
        
        Args:
            audio: Input audio array
            
        Returns:
            Fingerprint dictionary
        """
        # Compute spectrogram
        D = np.abs(librosa.stft(audio, n_fft=2048, hop_length=512))
        D_db = librosa.amplitude_to_db(D, ref=np.max)
        
        # Find peaks in spectrogram
        peaks = self._find_constellation_peaks(D_db)
        
        # Create peak pairs (anchor + target)
        peak_pairs = self._create_peak_pairs(peaks)
        
        # Generate hashes from peak pairs
        hashes = [self._hash_peak_pair(pair) for pair in peak_pairs]
        
        return {
            'method': 'peak_constellation',
            'hashes': hashes,
            'peak_pairs': peak_pairs,
            'peaks': peaks,
            'duration': len(audio) / self.sample_rate
        }
    
    def _create_mfcc_hash(self, audio: np.ndarray) -> Dict:
        """
        Create fingerprint based on MFCC features.
        
        Args:
            audio: Input audio array
            
        Returns:
            Fingerprint dictionary
        """
        # Extract MFCC features
        mfcc = self.feature_extractor.extract_mfcc(
            audio,
            n_mfcc=20,
            n_fft=2048,
            hop_length=512
        )
        
        # Compute statistics
        mfcc_mean = np.mean(mfcc, axis=1)
        mfcc_std = np.std(mfcc, axis=1)
        
        # Create quantized representation
        quantized = self._quantize_features(mfcc_mean, mfcc_std)
        
        # Generate hash
        hash_value = hashlib.sha256(quantized.tobytes()).hexdigest()
        
        return {
            'method': 'mfcc_hash',
            'hash': hash_value,
            'mfcc': mfcc,
            'mfcc_mean': mfcc_mean,
            'mfcc_std': mfcc_std,
            'duration': len(audio) / self.sample_rate
        }
    
    def _find_spectral_peaks(
        self,
        spectrogram: np.ndarray,
        threshold_percentile: float = 90
    ) -> List[Tuple[int, int]]:
        """
        Find peaks in spectrogram.
        
        Args:
            spectrogram: Input spectrogram
            threshold_percentile: Percentile threshold for peak detection
            
        Returns:
            List of (frequency_bin, time_frame) tuples
        """
        threshold = np.percentile(spectrogram, threshold_percentile)
        
        peaks = []
        for freq_idx in range(1, spectrogram.shape[0] - 1):
            for time_idx in range(1, spectrogram.shape[1] - 1):
                value = spectrogram[freq_idx, time_idx]
                
                # Check if it's a local maximum above threshold
                if value > threshold:
                    neighborhood = spectrogram[
                        freq_idx-1:freq_idx+2,
                        time_idx-1:time_idx+2
                    ]
                    if value == np.max(neighborhood):
                        peaks.append((freq_idx, time_idx))
        
        return peaks
    
    def _find_constellation_peaks(
        self,
        spectrogram: np.ndarray,
        num_peaks: int = 15
    ) -> List[Tuple[int, int, float]]:
        """
        Find constellation peaks for fingerprinting.
        
        Args:
            spectrogram: Input spectrogram in dB
            num_peaks: Number of peaks per time window
            
        Returns:
            List of (frequency_bin, time_frame, magnitude) tuples
        """
        peaks = []
        
        # Divide into time windows
        window_size = 50
        for t_start in range(0, spectrogram.shape[1], window_size // 2):
            t_end = min(t_start + window_size, spectrogram.shape[1])
            window = spectrogram[:, t_start:t_end]
            
            # Find top peaks in window
            flat_indices = np.argpartition(window.ravel(), -num_peaks)[-num_peaks:]
            peak_coords = np.unravel_index(flat_indices, window.shape)
            
            for freq_idx, time_offset in zip(*peak_coords):
                time_idx = t_start + time_offset
                magnitude = spectrogram[freq_idx, time_idx]
                peaks.append((freq_idx, time_idx, magnitude))
        
        return peaks
    
    def _create_peak_pairs(
        self,
        peaks: List[Tuple[int, int, float]],
        fan_value: int = 5,
        max_time_delta: int = 200
    ) -> List[Tuple]:
        """
        Create peak pairs for hashing (anchor + target).
        
        Args:
            peaks: List of peak locations
            fan_value: Number of target points per anchor
            max_time_delta: Maximum time difference between anchor and target
            
        Returns:
            List of peak pairs
        """
        pairs = []
        
        # Sort peaks by time
        peaks_sorted = sorted(peaks, key=lambda x: x[1])
        
        for i, anchor in enumerate(peaks_sorted):
            for j in range(i + 1, min(i + fan_value + 1, len(peaks_sorted))):
                target = peaks_sorted[j]
                
                # Check time delta constraint
                time_delta = target[1] - anchor[1]
                if 0 < time_delta <= max_time_delta:
                    pairs.append((anchor, target, time_delta))
        
        return pairs
    
    def _hash_peak_pair(self, pair: Tuple) -> str:
        """
        Create hash from peak pair.
        
        Args:
            pair: (anchor_peak, target_peak, time_delta)
            
        Returns:
            Hash string
        """
        anchor, target, time_delta = pair
        
        # Create hash from: anchor_freq, target_freq, time_delta
        data = f"{anchor[0]}|{target[0]}|{time_delta}"
        hash_value = hashlib.md5(data.encode()).hexdigest()
        
        return hash_value
    
    def _hash_peaks(self, peaks: List[Tuple[int, int]]) -> str:
        """
        Create hash from list of peaks.
        
        Args:
            peaks: List of (frequency, time) tuples
            
        Returns:
            Hash string
        """
        # Sort peaks and create string representation
        peaks_sorted = sorted(peaks)
        peaks_str = '|'.join([f"{f},{t}" for f, t in peaks_sorted[:100]])  # Limit to first 100
        
        # Create hash
        hash_value = hashlib.sha256(peaks_str.encode()).hexdigest()
        
        return hash_value
    
    def _quantize_features(
        self,
        mean: np.ndarray,
        std: np.ndarray,
        levels: int = 8
    ) -> np.ndarray:
        """
        Quantize feature values for hashing.
        
        Args:
            mean: Mean feature values
            std: Standard deviation values
            levels: Number of quantization levels
            
        Returns:
            Quantized features
        """
        # Normalize to [0, 1]
        features = np.concatenate([mean, std])
        normalized = (features - features.min()) / (features.max() - features.min() + 1e-8)
        
        # Quantize
        quantized = np.floor(normalized * (levels - 1)).astype(np.uint8)
        
        return quantized
    
    def compare_fingerprints(
        self,
        fp1: Dict,
        fp2: Dict,
        threshold: float = 0.7
    ) -> Tuple[bool, float]:
        """
        Compare two fingerprints and determine if they match.
        
        Args:
            fp1: First fingerprint
            fp2: Second fingerprint
            threshold: Matching threshold
            
        Returns:
            Tuple of (is_match, similarity_score)
        """
        if fp1['method'] != fp2['method']:
            logger.warning("Cannot compare fingerprints of different methods")
            return False, 0.0
        
        method = fp1['method']
        
        if method == 'spectral_hash':
            # Compare hashes directly
            similarity = 1.0 if fp1['hash'] == fp2['hash'] else 0.0
            
            # If hashes don't match, try mel spectrogram correlation
            if similarity < threshold and 'mel_spectrogram' in fp1 and 'mel_spectrogram' in fp2:
                similarity = self._compare_spectrograms(
                    fp1['mel_spectrogram'],
                    fp2['mel_spectrogram']
                )
        
        elif method == 'peak_constellation':
            # Compare hash overlap
            hashes1 = set(fp1['hashes'])
            hashes2 = set(fp2['hashes'])
            
            if len(hashes1) == 0 or len(hashes2) == 0:
                similarity = 0.0
            else:
                intersection = len(hashes1 & hashes2)
                union = len(hashes1 | hashes2)
                similarity = intersection / union
        
        elif method == 'mfcc_hash':
            # Compare hashes and MFCC correlation
            hash_match = 1.0 if fp1['hash'] == fp2['hash'] else 0.0
            
            mfcc_correlation = np.corrcoef(
                fp1['mfcc_mean'],
                fp2['mfcc_mean']
            )[0, 1]
            
            similarity = 0.5 * hash_match + 0.5 * max(0, mfcc_correlation)
        
        else:
            similarity = 0.0
        
        is_match = similarity >= threshold
        return is_match, float(similarity)
    
    def _compare_spectrograms(
        self,
        spec1: np.ndarray,
        spec2: np.ndarray
    ) -> float:
        """
        Compare two spectrograms using correlation.
        
        Args:
            spec1: First spectrogram
            spec2: Second spectrogram
            
        Returns:
            Similarity score
        """
        # Resize to same shape
        min_time = min(spec1.shape[1], spec2.shape[1])
        spec1_crop = spec1[:, :min_time]
        spec2_crop = spec2[:, :min_time]
        
        # Compute correlation
        correlation = np.corrcoef(
            spec1_crop.flatten(),
            spec2_crop.flatten()
        )[0, 1]
        
        return max(0, correlation)


# Import librosa here to avoid circular imports
import librosa
