"""
Audio matcher for finding advertisement occurrences using cross-correlation and DTW.
"""

import numpy as np
from scipy import signal
from scipy.spatial.distance import euclidean
from fastdtw import fastdtw
from typing import List, Dict, Tuple, Optional
import logging
from ..utils.feature_extractor import FeatureExtractor
from ..utils.audio_processor import AudioProcessor

logger = logging.getLogger(__name__)


class AudioMatcher:
    """Match reference audio against broadcast recordings."""
    
    def __init__(self, sample_rate: int = 22050):
        """
        Initialize AudioMatcher.
        
        Args:
            sample_rate: Sample rate for audio processing
        """
        self.sample_rate = sample_rate
        self.feature_extractor = FeatureExtractor(sample_rate)
        self.audio_processor = AudioProcessor(sample_rate)
    
    def find_matches_cross_correlation(
        self,
        reference_audio: np.ndarray,
        broadcast_audio: np.ndarray,
        threshold: float = 0.7,
        min_distance: int = None
    ) -> List[Dict]:
        """
        Find matches using cross-correlation in time domain.
        
        Args:
            reference_audio: Reference advertisement audio
            broadcast_audio: Full broadcast recording
            threshold: Correlation threshold for match detection
            min_distance: Minimum distance between peaks (in samples)
            
        Returns:
            List of match dictionaries with timestamps and scores
        """
        logger.info("Starting cross-correlation matching...")
        
        # Normalize audio
        ref = self.audio_processor.normalize_audio(reference_audio)
        broadcast = self.audio_processor.normalize_audio(broadcast_audio)
        
        # Compute cross-correlation
        correlation = signal.correlate(broadcast, ref, mode='valid')
        correlation = correlation / len(ref)  # Normalize
        
        # Find peaks
        if min_distance is None:
            min_distance = int(len(ref) * 0.8)  # 80% of reference length
        
        peaks, properties = signal.find_peaks(
            correlation,
            height=threshold,
            distance=min_distance
        )
        
        # Create match results
        matches = []
        for peak_idx, score in zip(peaks, properties['peak_heights']):
            start_time = peak_idx / self.sample_rate
            end_time = (peak_idx + len(ref)) / self.sample_rate
            
            matches.append({
                'start_time': start_time,
                'end_time': end_time,
                'duration': end_time - start_time,
                'confidence': float(score),
                'method': 'cross_correlation',
                'sample_index': int(peak_idx)
            })
        
        logger.info(f"Found {len(matches)} matches using cross-correlation")
        return matches
    
    def find_matches_spectral(
        self,
        reference_audio: np.ndarray,
        broadcast_audio: np.ndarray,
        threshold: float = 0.75,
        hop_length: int = 512
    ) -> List[Dict]:
        """
        Find matches using spectral features (MFCC-based).
        
        Args:
            reference_audio: Reference advertisement audio
            broadcast_audio: Full broadcast recording
            threshold: Similarity threshold for match detection
            hop_length: Hop length for feature extraction
            
        Returns:
            List of match dictionaries
        """
        logger.info("Starting spectral matching...")
        
        # Extract MFCC features for reference
        ref_mfcc = self.feature_extractor.extract_mfcc(
            reference_audio,
            n_mfcc=20,
            hop_length=hop_length
        )
        
        # Get reference duration in frames
        ref_frames = ref_mfcc.shape[1]
        ref_duration = len(reference_audio) / self.sample_rate
        
        # Segment broadcast into windows
        window_duration = ref_duration
        overlap = 0.5
        
        segments = self.audio_processor.segment_audio(
            broadcast_audio,
            segment_duration=window_duration,
            overlap=overlap
        )
        
        matches = []
        
        for segment in segments:
            # Extract MFCC for segment
            seg_mfcc = self.feature_extractor.extract_mfcc(
                segment['audio'],
                n_mfcc=20,
                hop_length=hop_length
            )
            
            # Ensure same number of frames
            min_frames = min(ref_frames, seg_mfcc.shape[1])
            ref_crop = ref_mfcc[:, :min_frames]
            seg_crop = seg_mfcc[:, :min_frames]
            
            # Compute similarity
            similarity = self.feature_extractor.compute_similarity(
                ref_crop,
                seg_crop,
                metric='cosine'
            )
            
            if similarity >= threshold:
                matches.append({
                    'start_time': segment['start_time'],
                    'end_time': segment['end_time'],
                    'duration': segment['duration'],
                    'confidence': float(similarity),
                    'method': 'spectral_mfcc'
                })
        
        # Merge overlapping matches
        matches = self._merge_overlapping_matches(matches)
        
        logger.info(f"Found {len(matches)} matches using spectral analysis")
        return matches
    
    def find_matches_dtw(
        self,
        reference_audio: np.ndarray,
        broadcast_audio: np.ndarray,
        threshold: float = 0.8,
        radius: int = 1
    ) -> List[Dict]:
        """
        Find matches using Dynamic Time Warping (DTW).
        
        Args:
            reference_audio: Reference advertisement audio
            broadcast_audio: Full broadcast recording
            threshold: DTW distance threshold (normalized)
            radius: DTW search radius
            
        Returns:
            List of match dictionaries
        """
        logger.info("Starting DTW matching...")
        
        # Extract features
        ref_features = self.feature_extractor.create_feature_fingerprint(
            reference_audio,
            use_delta=False
        ).T  # Shape: (time, features)
        
        ref_duration = len(reference_audio) / self.sample_rate
        
        # Segment broadcast
        segments = self.audio_processor.segment_audio(
            broadcast_audio,
            segment_duration=ref_duration,
            overlap=0.5
        )
        
        matches = []
        
        for segment in segments:
            seg_features = self.feature_extractor.create_feature_fingerprint(
                segment['audio'],
                use_delta=False
            ).T
            
            # Compute DTW distance
            try:
                distance, path = fastdtw(
                    ref_features,
                    seg_features,
                    radius=radius,
                    dist=euclidean
                )
                
                # Normalize distance by path length
                normalized_distance = distance / len(path)
                
                # Convert distance to similarity score
                similarity = 1 / (1 + normalized_distance)
                
                if similarity >= threshold:
                    matches.append({
                        'start_time': segment['start_time'],
                        'end_time': segment['end_time'],
                        'duration': segment['duration'],
                        'confidence': float(similarity),
                        'method': 'dtw',
                        'dtw_distance': float(distance),
                        'normalized_distance': float(normalized_distance)
                    })
            except Exception as e:
                logger.warning(f"DTW computation failed for segment at {segment['start_time']}s: {e}")
                continue
        
        # Merge overlapping matches
        matches = self._merge_overlapping_matches(matches)
        
        logger.info(f"Found {len(matches)} matches using DTW")
        return matches
    
    def find_matches_combined(
        self,
        reference_audio: np.ndarray,
        broadcast_audio: np.ndarray,
        methods: List[str] = None,
        vote_threshold: int = 2
    ) -> List[Dict]:
        """
        Find matches using multiple methods and combine results.
        
        Args:
            reference_audio: Reference advertisement audio
            broadcast_audio: Full broadcast recording
            methods: List of methods to use ['cross_correlation', 'spectral', 'dtw']
            vote_threshold: Minimum number of methods that must agree
            
        Returns:
            List of match dictionaries
        """
        if methods is None:
            methods = ['cross_correlation', 'spectral']
        
        logger.info(f"Starting combined matching with methods: {methods}")
        
        all_matches = []
        
        if 'cross_correlation' in methods:
            cc_matches = self.find_matches_cross_correlation(
                reference_audio,
                broadcast_audio,
                threshold=0.65
            )
            all_matches.extend(cc_matches)
        
        if 'spectral' in methods:
            spec_matches = self.find_matches_spectral(
                reference_audio,
                broadcast_audio,
                threshold=0.70
            )
            all_matches.extend(spec_matches)
        
        if 'dtw' in methods:
            dtw_matches = self.find_matches_dtw(
                reference_audio,
                broadcast_audio,
                threshold=0.75
            )
            all_matches.extend(dtw_matches)
        
        # Cluster matches by time proximity
        clustered = self._cluster_matches_by_time(all_matches, time_window=2.0)
        
        # Filter clusters by vote threshold
        final_matches = []
        for cluster in clustered:
            if len(cluster) >= vote_threshold:
                # Average the results
                avg_match = self._average_matches(cluster)
                avg_match['vote_count'] = len(cluster)
                avg_match['methods_used'] = list(set([m['method'] for m in cluster]))
                final_matches.append(avg_match)
        
        logger.info(f"Found {len(final_matches)} high-confidence matches")
        return final_matches
    
    def _merge_overlapping_matches(
        self,
        matches: List[Dict],
        overlap_threshold: float = 0.5
    ) -> List[Dict]:
        """
        Merge overlapping match detections.
        
        Args:
            matches: List of match dictionaries
            overlap_threshold: Minimum overlap ratio to merge
            
        Returns:
            List of merged matches
        """
        if not matches:
            return []
        
        # Sort by start time
        sorted_matches = sorted(matches, key=lambda x: x['start_time'])
        
        merged = [sorted_matches[0]]
        
        for current in sorted_matches[1:]:
            last = merged[-1]
            
            # Calculate overlap
            overlap_start = max(last['start_time'], current['start_time'])
            overlap_end = min(last['end_time'], current['end_time'])
            overlap_duration = max(0, overlap_end - overlap_start)
            
            min_duration = min(last['duration'], current['duration'])
            overlap_ratio = overlap_duration / min_duration if min_duration > 0 else 0
            
            if overlap_ratio >= overlap_threshold:
                # Merge: use earliest start, latest end, max confidence
                merged[-1] = {
                    'start_time': min(last['start_time'], current['start_time']),
                    'end_time': max(last['end_time'], current['end_time']),
                    'duration': max(last['end_time'], current['end_time']) - 
                               min(last['start_time'], current['start_time']),
                    'confidence': max(last['confidence'], current['confidence']),
                    'method': last['method'] + '+' + current['method'] if last['method'] != current['method'] else last['method']
                }
            else:
                merged.append(current)
        
        return merged
    
    def _cluster_matches_by_time(
        self,
        matches: List[Dict],
        time_window: float = 2.0
    ) -> List[List[Dict]]:
        """
        Cluster matches that occur within a time window.
        
        Args:
            matches: List of match dictionaries
            time_window: Time window in seconds
            
        Returns:
            List of match clusters
        """
        if not matches:
            return []
        
        sorted_matches = sorted(matches, key=lambda x: x['start_time'])
        
        clusters = []
        current_cluster = [sorted_matches[0]]
        
        for match in sorted_matches[1:]:
            # Check if match is within time window of cluster
            cluster_end = max(m['end_time'] for m in current_cluster)
            
            if match['start_time'] - cluster_end <= time_window:
                current_cluster.append(match)
            else:
                clusters.append(current_cluster)
                current_cluster = [match]
        
        clusters.append(current_cluster)
        
        return clusters
    
    def _average_matches(self, matches: List[Dict]) -> Dict:
        """
        Average multiple matches into a single match.
        
        Args:
            matches: List of match dictionaries
            
        Returns:
            Averaged match dictionary
        """
        avg_start = np.mean([m['start_time'] for m in matches])
        avg_end = np.mean([m['end_time'] for m in matches])
        avg_confidence = np.mean([m['confidence'] for m in matches])
        
        return {
            'start_time': float(avg_start),
            'end_time': float(avg_end),
            'duration': float(avg_end - avg_start),
            'confidence': float(avg_confidence),
            'method': 'combined'
        }
