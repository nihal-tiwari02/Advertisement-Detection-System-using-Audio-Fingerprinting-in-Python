# System Architecture

## Overview

The Radio Advertisement Detection System uses a modular architecture with multiple detection algorithms and comprehensive reporting capabilities.

## Architecture Diagram

```
┌─────────────────────────────────────────────────────────────┐
│                     AdDetector (Main API)                    │
│  - Orchestrates detection pipeline                          │
│  - Manages reference ads                                     │
│  - Generates reports                                         │
└─────────────────┬───────────────────────────┬───────────────┘
                  │                           │
        ┌─────────▼─────────┐       ┌────────▼────────┐
        │  AudioProcessor   │       │  ReportGenerator │
        │  - Load audio     │       │  - JSON reports  │
        │  - Preprocess     │       │  - CSV reports   │
        │  - Segment        │       │  - HTML reports  │
        └─────────┬─────────┘       └──────────────────┘
                  │
        ┌─────────▼─────────┐
        │ FeatureExtractor  │
        │  - MFCC           │
        │  - Chroma         │
        │  - Spectral       │
        └─────────┬─────────┘
                  │
    ┌─────────────┼─────────────┐
    │             │             │
┌───▼───┐   ┌────▼────┐   ┌───▼────┐
│Matcher│   │Fingerpr.│   │Detector│
│ - CC  │   │ - Spec  │   │ - DTW  │
│ - Spec│   │ - Peaks │   │ - Comb │
└───────┘   └─────────┘   └────────┘
```

## Component Details

### 1. AdDetector (Core Orchestrator)

**Responsibilities:**
- Main API entry point
- Reference advertisement management
- Detection pipeline orchestration
- Result aggregation and summarization
- Report generation coordination

**Key Methods:**
- `load_reference_ad()`
- `detect_ads_in_broadcast()`
- `generate_report()`

### 2. AudioProcessor (Utilities)

**Responsibilities:**
- Audio file I/O operations
- Format conversion
- Audio preprocessing
- Segmentation

**Features:**
- Multiple format support (WAV, MP3, FLAC, etc.)
- Normalization
- Silence removal
- Pre-emphasis filtering
- Chunked processing for large files

### 3. FeatureExtractor (Utilities)

**Responsibilities:**
- Audio feature extraction
- Feature computation
- Similarity metrics

**Features:**
- MFCC (Mel-Frequency Cepstral Coefficients)
- Chroma features
- Spectral contrast
- Zero-crossing rate
- Spectral centroid/rolloff
- Mel spectrograms
- Tonnetz features

### 4. AudioMatcher (Core)

**Responsibilities:**
- Match detection algorithms
- Cross-correlation analysis
- Spectral matching
- DTW alignment

**Methods:**
- Cross-correlation (time domain)
- MFCC-based spectral matching
- Dynamic Time Warping
- Combined ensemble matching

### 5. AudioFingerprinter (Core)

**Responsibilities:**
- Audio fingerprint creation
- Hash generation
- Fingerprint comparison

**Methods:**
- Spectral hash
- Peak constellation (Shazam-like)
- MFCC hash

### 6. ReportGenerator (Utilities)

**Responsibilities:**
- Multi-format report generation
- Data formatting
- Statistical summaries

**Formats:**
- JSON (structured data)
- CSV (tabular)
- HTML (interactive visual)
- Plain text (human-readable)

## Detection Pipeline

### Standard Detection Flow

```
1. Load Reference Ad
   ├─> Load audio file
   ├─> Preprocess (normalize, remove silence)
   └─> Create fingerprint

2. Load Broadcast
   ├─> Load full file or chunks
   └─> Preprocess

3. Detection
   ├─> Cross-Correlation
   │   ├─> Compute correlation
   │   └─> Find peaks
   ├─> Spectral Matching
   │   ├─> Extract MFCC features
   │   ├─> Segment broadcast
   │   └─> Compare features
   ├─> DTW Matching
   │   ├─> Extract feature sequences
   │   └─> Compute DTW distance
   └─> Fingerprint Matching
       ├─> Create broadcast fingerprints
       └─> Compare with reference

4. Aggregation
   ├─> Merge overlapping detections
   ├─> Apply confidence threshold
   └─> Sort by time

5. Reporting
   ├─> Generate summary statistics
   └─> Create formatted reports
```

## Algorithm Details

### Cross-Correlation

**Principle:** Direct time-domain signal comparison

**Process:**
1. Normalize reference and broadcast audio
2. Compute cross-correlation: `C[k] = Σ(ref[i] * broadcast[i+k])`
3. Find peaks above threshold
4. Report matches with confidence scores

**Advantages:**
- Fast computation
- Simple implementation
- Exact match detection

**Disadvantages:**
- Sensitive to noise
- No tempo variation tolerance
- Requires similar audio quality

### Spectral Matching (MFCC)

**Principle:** Compare audio using perceptual features

**Process:**
1. Extract MFCC features from reference
2. Segment broadcast into windows
3. Extract MFCC from each window
4. Compute cosine similarity
5. Report matches above threshold

**Advantages:**
- Robust to noise
- Perceptually motivated
- Good for compressed audio

**Disadvantages:**
- Slower than cross-correlation
- Requires parameter tuning
- Less precise timing

### Dynamic Time Warping (DTW)

**Principle:** Align sequences with different time scales

**Process:**
1. Extract feature sequences
2. Compute optimal alignment path
3. Calculate alignment cost
4. Convert to similarity score

**Advantages:**
- Handles tempo variations
- Robust to time-stretching
- Good for degraded audio

**Disadvantages:**
- Computationally expensive
- Memory intensive
- Slower processing

### Audio Fingerprinting

**Principle:** Create compact audio signatures

**Spectral Hash:**
1. Compute mel spectrogram
2. Find spectral peaks
3. Generate hash from peak locations

**Peak Constellation:**
1. Find local maxima in spectrogram
2. Create peak pairs (anchor + target)
3. Hash peak relationships
4. Match hash overlaps

**Advantages:**
- Fast matching
- Memory efficient
- Good for large databases

**Disadvantages:**
- Requires preprocessing
- Less precise for short clips
- Sensitive to distortion

### Combined Method

**Principle:** Ensemble voting for robust detection

**Process:**
1. Run multiple detection methods
2. Cluster detections by time proximity
3. Apply voting threshold
4. Average results from agreeing methods

**Advantages:**
- Highest accuracy
- Reduces false positives
- Balanced performance

**Disadvantages:**
- Slower (multiple methods)
- More complex
- Higher computational cost

## Performance Considerations

### Memory Usage

- **Full Load:** Entire broadcast in memory
  - Suitable for files < 30 minutes
  - Fast processing
  
- **Chunked Processing:** Process in segments
  - Suitable for long broadcasts
  - Lower memory usage
  - Slightly slower

### Processing Time

**Factors:**
- Broadcast duration
- Number of reference ads
- Detection method
- Sample rate
- Chunk size

**Optimization:**
- Use lower sample rates (16kHz) for faster processing
- Process in chunks for large files
- Use cross-correlation for speed
- Parallel processing for multiple ads

### Accuracy vs Speed Trade-offs

| Method | Speed | Accuracy | Use Case |
|--------|-------|----------|----------|
| Cross-Correlation | Fast | Good | Clean audio |
| Spectral | Medium | Better | General use |
| DTW | Slow | Best | Degraded audio |
| Combined | Medium | Best | Production |

## Extensibility

### Adding New Detection Methods

1. Create method in `AudioMatcher` class
2. Follow interface: `find_matches_*()` returns list of matches
3. Update `AdDetector._detect_in_audio()` to handle new method

### Adding New Features

1. Add extraction method to `FeatureExtractor`
2. Update `extract_all_features()` if appropriate
3. Use in fingerprinting or matching algorithms

### Adding New Report Formats

1. Add generation method to `ReportGenerator`
2. Follow interface: `_generate_*_report()` returns string
3. Update `generate_report()` method

## Configuration

System behavior can be configured via:
- Constructor parameters
- Configuration files (YAML)
- Method parameters
- Environment variables

See `config/default_config.yaml` for all options.

## Error Handling

The system handles:
- Missing files gracefully
- Audio format conversion errors
- Memory constraints with chunking
- Invalid parameter values
- Processing failures per-ad (continues with others)

## Logging

All components use Python's logging framework:
- INFO: Progress and status
- WARNING: Non-critical issues
- ERROR: Critical failures

Enable with:
```python
import logging
logging.basicConfig(level=logging.INFO)
```
