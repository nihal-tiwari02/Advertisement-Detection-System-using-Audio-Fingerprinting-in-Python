"""Test suite for FeatureExtractor."""

import pytest
import numpy as np
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from ad_detector.utils.feature_extractor import FeatureExtractor


class TestFeatureExtractor:
    """Test FeatureExtractor functionality."""
    
    def setup_method(self):
        """Set up test fixtures."""
        self.extractor = FeatureExtractor(sample_rate=22050)
        self.test_audio = self._create_test_audio()
    
    def _create_test_audio(self, duration=2.0):
        """Create synthetic test audio."""
        t = np.linspace(0, duration, int(self.extractor.sample_rate * duration))
        # Mix of frequencies
        audio = np.sin(2 * np.pi * 440 * t) + 0.5 * np.sin(2 * np.pi * 880 * t)
        return audio
    
    def test_initialization(self):
        """Test FeatureExtractor initialization."""
        assert self.extractor.sample_rate == 22050
    
    def test_extract_mfcc(self):
        """Test MFCC extraction."""
        mfcc = self.extractor.extract_mfcc(self.test_audio, n_mfcc=13)
        
        assert mfcc.shape[0] == 13
        assert mfcc.shape[1] > 0
    
    def test_extract_chroma(self):
        """Test chroma extraction."""
        chroma = self.extractor.extract_chroma(self.test_audio)
        
        assert chroma.shape[0] == 12  # 12 pitch classes
        assert chroma.shape[1] > 0
    
    def test_extract_spectral_contrast(self):
        """Test spectral contrast extraction."""
        contrast = self.extractor.extract_spectral_contrast(self.test_audio)
        
        assert contrast.shape[0] > 0
        assert contrast.shape[1] > 0
    
    def test_extract_zero_crossing_rate(self):
        """Test zero-crossing rate extraction."""
        zcr = self.extractor.extract_zero_crossing_rate(self.test_audio)
        
        assert zcr.shape[0] == 1
        assert zcr.shape[1] > 0
        assert np.all(zcr >= 0)
    
    def test_extract_spectral_centroid(self):
        """Test spectral centroid extraction."""
        centroid = self.extractor.extract_spectral_centroid(self.test_audio)
        
        assert centroid.shape[0] == 1
        assert centroid.shape[1] > 0
        assert np.all(centroid >= 0)
    
    def test_extract_mel_spectrogram(self):
        """Test mel spectrogram extraction."""
        mel_spec = self.extractor.extract_mel_spectrogram(self.test_audio, n_mels=128)
        
        assert mel_spec.shape[0] == 128
        assert mel_spec.shape[1] > 0
    
    def test_extract_all_features(self):
        """Test extraction of all features."""
        features = self.extractor.extract_all_features(self.test_audio)
        
        assert 'mfcc' in features
        assert 'chroma' in features
        assert 'spectral_contrast' in features
        assert 'zcr' in features
        assert 'spectral_centroid' in features
        assert 'spectral_rolloff' in features
        assert 'mel_spectrogram' in features
        assert 'tonnetz' in features
    
    def test_compute_feature_statistics(self):
        """Test feature statistics computation."""
        mfcc = self.extractor.extract_mfcc(self.test_audio)
        stats = self.extractor.compute_feature_statistics(mfcc)
        
        assert 'mean' in stats
        assert 'std' in stats
        assert 'median' in stats
        assert 'min' in stats
        assert 'max' in stats
        assert len(stats['mean']) == mfcc.shape[0]
    
    def test_create_feature_fingerprint(self):
        """Test feature fingerprint creation."""
        fingerprint = self.extractor.create_feature_fingerprint(
            self.test_audio,
            use_delta=True
        )
        
        assert fingerprint.shape[0] > 0
        assert fingerprint.shape[1] > 0
    
    def test_compute_similarity_cosine(self):
        """Test cosine similarity computation."""
        features1 = self.extractor.extract_mfcc(self.test_audio)
        features2 = self.extractor.extract_mfcc(self.test_audio)
        
        similarity = self.extractor.compute_similarity(
            features1,
            features2,
            metric='cosine'
        )
        
        assert 0.0 <= similarity <= 1.0
        assert similarity > 0.99  # Should be nearly identical
    
    def test_compute_similarity_euclidean(self):
        """Test Euclidean similarity computation."""
        features1 = self.extractor.extract_mfcc(self.test_audio)
        features2 = self.extractor.extract_mfcc(self.test_audio)
        
        similarity = self.extractor.compute_similarity(
            features1,
            features2,
            metric='euclidean'
        )
        
        assert 0.0 <= similarity <= 1.0
        assert similarity > 0.9
    
    def test_compute_similarity_correlation(self):
        """Test correlation similarity computation."""
        features1 = self.extractor.extract_mfcc(self.test_audio)
        features2 = self.extractor.extract_mfcc(self.test_audio)
        
        similarity = self.extractor.compute_similarity(
            features1,
            features2,
            metric='correlation'
        )
        
        assert similarity > 0.99  # Should be nearly 1.0


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
