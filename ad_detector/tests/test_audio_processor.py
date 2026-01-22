"""Test suite for AudioProcessor."""

import pytest
import numpy as np
from pathlib import Path
import sys

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from ad_detector.utils.audio_processor import AudioProcessor


class TestAudioProcessor:
    """Test AudioProcessor functionality."""
    
    def setup_method(self):
        """Set up test fixtures."""
        self.processor = AudioProcessor(sample_rate=22050)
        # Create synthetic test audio
        self.duration = 1.0
        self.test_audio = self._create_test_audio(self.duration)
    
    def _create_test_audio(self, duration, frequency=440):
        """Create synthetic sine wave audio."""
        t = np.linspace(0, duration, int(self.processor.sample_rate * duration))
        audio = np.sin(2 * np.pi * frequency * t)
        return audio
    
    def test_initialization(self):
        """Test AudioProcessor initialization."""
        assert self.processor.sample_rate == 22050
    
    def test_normalize_audio(self):
        """Test audio normalization."""
        audio = np.array([0.5, 1.0, -0.5, -1.0])
        normalized = self.processor.normalize_audio(audio)
        
        assert np.max(np.abs(normalized)) <= 1.0
        assert np.allclose(normalized, audio)  # Already normalized
    
    def test_normalize_audio_with_scaling(self):
        """Test normalization with scaling."""
        audio = np.array([1.0, 2.0, -1.0, -2.0])
        normalized = self.processor.normalize_audio(audio)
        
        assert np.max(np.abs(normalized)) == 1.0
        assert np.allclose(normalized, audio / 2.0)
    
    def test_preemphasis(self):
        """Test pre-emphasis filter."""
        emphasized = self.processor.apply_preemphasis(self.test_audio)
        
        assert len(emphasized) == len(self.test_audio)
        assert not np.allclose(emphasized, self.test_audio)
    
    def test_segment_audio(self):
        """Test audio segmentation."""
        segment_duration = 0.5
        segments = self.processor.segment_audio(
            self.test_audio,
            segment_duration=segment_duration,
            overlap=0.0
        )
        
        assert len(segments) >= 2
        assert segments[0]['duration'] == segment_duration
        assert 'audio' in segments[0]
        assert 'start_time' in segments[0]
    
    def test_segment_audio_with_overlap(self):
        """Test segmentation with overlap."""
        segments = self.processor.segment_audio(
            self.test_audio,
            segment_duration=0.5,
            overlap=0.5
        )
        
        assert len(segments) >= 3
    
    def test_compute_energy(self):
        """Test energy computation."""
        energy = self.processor.compute_energy(self.test_audio)
        
        assert len(energy) > 0
        assert np.all(energy >= 0)
    
    def test_convert_to_mono(self):
        """Test stereo to mono conversion."""
        # Create stereo audio
        stereo = np.array([[1.0, 2.0], [3.0, 4.0]])
        mono = self.processor.convert_to_mono(stereo)
        
        expected = np.array([2.0, 3.0])
        assert np.allclose(mono, expected)
    
    def test_convert_to_mono_already_mono(self):
        """Test mono audio remains unchanged."""
        mono = self.processor.convert_to_mono(self.test_audio)
        
        assert np.allclose(mono, self.test_audio)
    
    def test_resample_audio(self):
        """Test audio resampling."""
        orig_sr = 22050
        target_sr = 16000
        
        resampled = self.processor.resample_audio(
            self.test_audio,
            orig_sr,
            target_sr
        )
        
        expected_length = int(len(self.test_audio) * target_sr / orig_sr)
        assert abs(len(resampled) - expected_length) <= 1
    
    def test_resample_same_rate(self):
        """Test resampling with same rate returns original."""
        resampled = self.processor.resample_audio(
            self.test_audio,
            22050,
            22050
        )
        
        assert np.allclose(resampled, self.test_audio)


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
