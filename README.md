# Radio Advertisement Detection System

A Python-based automated system for detecting advertisement occurrences in long radio broadcast recordings using advanced digital signal processing (DSP) techniques.

## Overview

Radio stations often provide long broadcast recordings as proof of advertisement airtime. Manually verifying these recordings is time-consuming and inefficient. This project automates the detection process using multiple DSP techniques including:

- **Cross-Correlation**: Fast time-domain matching for exact audio matches
- **Spectral Analysis**: MFCC-based feature matching for robust detection
- **Audio Fingerprinting**: Spectral hash and constellation-based identification
- **Dynamic Time Warping (DTW)**: Handles tempo variations and audio distortions
- **Combined Method**: Ensemble approach for highest accuracy

## Features

- ✅ Multiple detection algorithms (cross-correlation, spectral, DTW, fingerprinting)
- ✅ Support for various audio formats (WAV, MP3, FLAC, OGG, M4A)
- ✅ Batch processing of multiple reference advertisements
- ✅ Chunked processing for large broadcast files
- ✅ Comprehensive reporting (JSON, CSV, HTML, plain text)
- ✅ Detailed confidence scores and timing information
- ✅ Pre-processing with silence removal and normalization
- ✅ Command-line interface for easy integration
- ✅ Python API for custom workflows

## Installation

### Requirements

- Python 3.8 or higher
- FFmpeg (for audio format conversion)

### Install Dependencies

```bash
pip install -r requirements.txt
```

### Install FFmpeg

**Ubuntu/Debian:**
```bash
sudo apt-get update
sudo apt-get install ffmpeg
```

**macOS:**
```bash
brew install ffmpeg
```

**Windows:**
Download from [ffmpeg.org](https://ffmpeg.org/download.html)

## Quick Start

### 1. Prepare Your Data

```
data/
├── reference_ads/          # Place reference ad audio files here
│   ├── commercial_1.wav
│   ├── commercial_2.wav
│   └── ...
├── broadcasts/            # Place broadcast recordings here
│   └── broadcast_recording.wav
└── reports/              # Generated reports will be saved here
```

### 2. Basic Usage

```python
from ad_detector import AdDetector

# Initialize detector
detector = AdDetector(
    detection_method='combined',
    confidence_threshold=0.7
)

# Load reference advertisements
detector.load_multiple_reference_ads('data/reference_ads')

# Detect ads in broadcast
results = detector.detect_ads_in_broadcast(
    'data/broadcasts/broadcast_recording.wav'
)

# Get summary
summary = detector.get_detection_summary(results)
print(f"Found {summary['total_detections']} ad occurrences")

# Generate report
detector.generate_report(
    results,
    output_file='data/reports/detection_report.html',
    format='html'
)
```

### 3. Command-Line Interface

```bash
# Basic detection
python examples/cli_detector.py \
    --broadcast data/broadcasts/recording.wav \
    --reference-dir data/reference_ads \
    --method combined \
    --threshold 0.7

# Specific reference ads
python examples/cli_detector.py \
    --broadcast data/broadcasts/recording.wav \
    --reference-file data/reference_ads/ad1.wav \
    --reference-file data/reference_ads/ad2.wav \
    --format json csv html

# Process large files in chunks
python examples/cli_detector.py \
    --broadcast data/broadcasts/long_recording.wav \
    --reference-dir data/reference_ads \
    --chunk-duration 300 \
    --verbose
```

## Detection Methods

### Cross-Correlation
- **Best for**: Exact matches, unmodified audio
- **Speed**: Fastest
- **Robustness**: Low (sensitive to noise)

```python
detector = AdDetector(detection_method='cross_correlation')
```

### Spectral (MFCC-based)
- **Best for**: General-purpose detection, noisy environments
- **Speed**: Fast
- **Robustness**: High

```python
detector = AdDetector(detection_method='spectral')
```

### Dynamic Time Warping (DTW)
- **Best for**: Audio with tempo variations, time-stretched content
- **Speed**: Slow
- **Robustness**: Very High

```python
detector = AdDetector(detection_method='dtw')
```

### Combined
- **Best for**: Maximum accuracy, production use
- **Speed**: Moderate
- **Robustness**: Highest (ensemble voting)

```python
detector = AdDetector(detection_method='combined')
```

## Advanced Usage

### Custom Detection Pipeline

```python
from ad_detector.core import AudioFingerprinter, AudioMatcher
from ad_detector.utils import AudioProcessor, FeatureExtractor

# Initialize components
processor = AudioProcessor(sample_rate=22050)
matcher = AudioMatcher(sample_rate=22050)

# Load audio
ref_audio, _ = processor.load_audio('reference_ad.wav')
broadcast, _ = processor.load_audio('broadcast.wav')

# Preprocess
ref_audio = processor.normalize_audio(ref_audio)
broadcast = processor.normalize_audio(broadcast)

# Find matches
matches = matcher.find_matches_cross_correlation(
    ref_audio,
    broadcast,
    threshold=0.75
)

print(f"Found {len(matches)} matches")
for match in matches:
    print(f"  Time: {match['start_time']:.2f}s - {match['end_time']:.2f}s, "
          f"Confidence: {match['confidence']:.3f}")
```

### Audio Fingerprinting

```python
from ad_detector.core import AudioFingerprinter

fingerprinter = AudioFingerprinter()

# Create fingerprint
fp1 = fingerprinter.create_fingerprint(audio1, method='spectral_hash')
fp2 = fingerprinter.create_fingerprint(audio2, method='spectral_hash')

# Compare fingerprints
is_match, similarity = fingerprinter.compare_fingerprints(fp1, fp2)
print(f"Match: {is_match}, Similarity: {similarity:.3f}")
```

### Feature Extraction

```python
from ad_detector.utils import FeatureExtractor

extractor = FeatureExtractor()

# Extract features
mfcc = extractor.extract_mfcc(audio)
chroma = extractor.extract_chroma(audio)
spectral_contrast = extractor.extract_spectral_contrast(audio)

# Compute similarity
similarity = extractor.compute_similarity(features1, features2, metric='cosine')
```

## Report Formats

### JSON Report
Structured data with all detection information:
```json
{
  "broadcast_file": "recording.wav",
  "total_detections": 5,
  "detections": [
    {
      "ad_id": "commercial_1",
      "start_time": 120.5,
      "end_time": 150.2,
      "confidence": 0.89
    }
  ]
}
```

### CSV Report
Tabular format for spreadsheet analysis:
```
Ad ID,Start Time (s),End Time (s),Duration (s),Confidence,Detection Method
commercial_1,120.50,150.20,29.70,0.8900,combined
```

### HTML Report
Visual report with interactive elements and color-coded confidence levels.

### Text Report
Plain text format for terminal viewing and logging.

## Performance Optimization

### Large Broadcast Files

```python
# Process in chunks (recommended for files > 30 minutes)
results = detector.detect_ads_in_broadcast(
    'large_broadcast.wav',
    chunk_duration=300  # 5-minute chunks
)
```

### Parallel Processing

```python
from concurrent.futures import ProcessPoolExecutor

def detect_single_ad(ad_id):
    detector = AdDetector()
    detector.load_reference_ad(ad_id, f'ads/{ad_id}.wav')
    return detector.detect_ads_in_broadcast('broadcast.wav')

# Process multiple ads in parallel
with ProcessPoolExecutor() as executor:
    results = list(executor.map(detect_single_ad, ad_ids))
```

## Configuration

### Sample Rate Selection

- **22050 Hz**: Default, good balance of accuracy and speed
- **44100 Hz**: Higher quality, slower processing
- **16000 Hz**: Faster processing, slightly lower accuracy

```python
detector = AdDetector(sample_rate=16000)
```

### Confidence Threshold

- **0.6-0.65**: More detections, higher false positive rate
- **0.7-0.75**: Balanced (recommended)
- **0.8-0.9**: Fewer detections, very high precision

```python
detector = AdDetector(confidence_threshold=0.75)
```

## Testing

Run the test suite:

```bash
pytest ad_detector/tests/ -v --cov=ad_detector
```

## Examples

See the `examples/` directory for more examples:

- `basic_detection.py`: Simple detection workflow
- `compare_methods.py`: Compare different detection methods
- `cli_detector.py`: Command-line interface

## API Reference

### AdDetector

Main class for advertisement detection.

**Methods:**
- `load_reference_ad(ad_id, file_path)`: Load a reference advertisement
- `load_multiple_reference_ads(directory)`: Load all ads from directory
- `detect_ads_in_broadcast(broadcast_file)`: Detect ads in broadcast
- `generate_report(results, output_file, format)`: Generate detection report
- `get_detection_summary(results)`: Get summary statistics

### AudioProcessor

Audio loading and preprocessing utilities.

**Methods:**
- `load_audio(file_path)`: Load audio file
- `normalize_audio(audio)`: Normalize audio amplitude
- `remove_silence(audio)`: Remove silent segments
- `segment_audio(audio, duration)`: Split audio into segments

### FeatureExtractor

Extract audio features for analysis.

**Methods:**
- `extract_mfcc(audio)`: Extract MFCC features
- `extract_chroma(audio)`: Extract chroma features
- `extract_spectral_contrast(audio)`: Extract spectral contrast
- `compute_similarity(features1, features2)`: Compute feature similarity

## Troubleshooting

### Audio Loading Issues

```python
# If you encounter loading errors, try:
import librosa
audio, sr = librosa.load('file.mp3', sr=22050, mono=True)
```

### Memory Issues with Large Files

```python
# Use chunked processing:
results = detector.detect_ads_in_broadcast(
    'huge_file.wav',
    chunk_duration=180  # 3-minute chunks
)
```

### Low Detection Rate

- Try lowering confidence threshold
- Use 'combined' method for better accuracy
- Ensure reference audio quality is good
- Check that reference and broadcast have similar audio characteristics

## License

MIT License - See LICENSE file for details

## Contributing

Contributions are welcome! Please feel free to submit pull requests or open issues.

## Citation

If you use this system in your research, please cite:

```bibtex
@software{radio_ad_detector,
  title = {Radio Advertisement Detection System},
  author = {Radio Ad Detection Team},
  year = {2024},
  description = {Automated advertisement detection using DSP techniques}
}
```

## Contact

For questions or support, please open an issue on the project repository.

## Acknowledgments

- Librosa library for audio processing
- SciPy for signal processing algorithms
- FastDTW for efficient dynamic time warping
