"""
Main advertisement detector that orchestrates the detection pipeline.
"""

import numpy as np
from pathlib import Path
from typing import List, Dict, Union, Optional
import logging
from .fingerprint import AudioFingerprinter
from .matcher import AudioMatcher
from ..utils.audio_processor import AudioProcessor
from ..utils.report_generator import ReportGenerator

logger = logging.getLogger(__name__)


class AdDetector:
    """Main class for detecting advertisements in broadcast recordings."""
    
    def __init__(
        self,
        sample_rate: int = 22050,
        detection_method: str = 'combined',
        confidence_threshold: float = 0.7
    ):
        """
        Initialize AdDetector.
        
        Args:
            sample_rate: Sample rate for audio processing
            detection_method: Detection method ('cross_correlation', 'spectral', 'dtw', 'combined', 'fingerprint')
            confidence_threshold: Minimum confidence for match reporting
        """
        self.sample_rate = sample_rate
        self.detection_method = detection_method
        self.confidence_threshold = confidence_threshold
        
        # Initialize components
        self.audio_processor = AudioProcessor(sample_rate)
        self.fingerprinter = AudioFingerprinter(sample_rate)
        self.matcher = AudioMatcher(sample_rate)
        self.report_generator = ReportGenerator()
        
        # Storage for reference ads
        self.reference_ads = {}
        
        logger.info(f"AdDetector initialized with method: {detection_method}")
    
    def load_reference_ad(
        self,
        ad_id: str,
        file_path: Union[str, Path],
        preprocess: bool = True
    ) -> None:
        """
        Load a reference advertisement audio file.
        
        Args:
            ad_id: Unique identifier for the advertisement
            file_path: Path to audio file
            preprocess: Apply preprocessing (normalization, silence removal)
        """
        logger.info(f"Loading reference ad: {ad_id}")
        
        # Load audio
        audio, sr = self.audio_processor.load_audio(file_path)
        
        # Preprocess if requested
        if preprocess:
            audio = self.audio_processor.normalize_audio(audio)
            audio, _ = self.audio_processor.remove_silence(audio, top_db=25)
        
        # Create fingerprint
        fingerprint = self.fingerprinter.create_fingerprint(
            audio,
            method='spectral_hash'
        )
        
        # Store reference
        self.reference_ads[ad_id] = {
            'audio': audio,
            'file_path': str(file_path),
            'duration': len(audio) / self.sample_rate,
            'fingerprint': fingerprint,
            'sample_rate': self.sample_rate
        }
        
        logger.info(f"Reference ad '{ad_id}' loaded successfully (duration: {self.reference_ads[ad_id]['duration']:.2f}s)")
    
    def load_multiple_reference_ads(
        self,
        ad_directory: Union[str, Path],
        extensions: List[str] = None
    ) -> None:
        """
        Load multiple reference ads from a directory.
        
        Args:
            ad_directory: Path to directory containing reference ad files
            extensions: List of file extensions to load (default: common audio formats)
        """
        if extensions is None:
            extensions = ['.wav', '.mp3', '.flac', '.ogg', '.m4a']
        
        ad_dir = Path(ad_directory)
        
        if not ad_dir.exists():
            logger.error(f"Directory not found: {ad_directory}")
            return
        
        # Find all audio files
        audio_files = []
        for ext in extensions:
            audio_files.extend(ad_dir.glob(f"*{ext}"))
            audio_files.extend(ad_dir.glob(f"*{ext.upper()}"))
        
        logger.info(f"Found {len(audio_files)} reference ad files")
        
        for audio_file in audio_files:
            ad_id = audio_file.stem  # Use filename without extension as ID
            try:
                self.load_reference_ad(ad_id, audio_file)
            except Exception as e:
                logger.error(f"Failed to load {audio_file}: {e}")
    
    def detect_ads_in_broadcast(
        self,
        broadcast_file: Union[str, Path],
        ad_ids: Optional[List[str]] = None,
        chunk_duration: Optional[float] = None
    ) -> Dict:
        """
        Detect advertisements in a broadcast recording.
        
        Args:
            broadcast_file: Path to broadcast audio file
            ad_ids: List of specific ad IDs to search for (None = all loaded ads)
            chunk_duration: Process broadcast in chunks of this duration (seconds)
            
        Returns:
            Dictionary containing detection results
        """
        logger.info(f"Starting ad detection in: {broadcast_file}")
        
        # Check if any reference ads are loaded
        if not self.reference_ads:
            raise ValueError("No reference ads loaded. Use load_reference_ad() first.")
        
        # Determine which ads to search for
        if ad_ids is None:
            ad_ids = list(self.reference_ads.keys())
        
        # Get broadcast duration
        broadcast_duration = self.audio_processor.get_audio_duration(broadcast_file)
        logger.info(f"Broadcast duration: {broadcast_duration:.2f}s")
        
        # Process broadcast (in chunks if specified)
        if chunk_duration and broadcast_duration > chunk_duration:
            results = self._detect_in_chunks(broadcast_file, ad_ids, chunk_duration)
        else:
            # Load full broadcast
            broadcast_audio, _ = self.audio_processor.load_audio(broadcast_file)
            results = self._detect_in_audio(broadcast_audio, ad_ids)
        
        # Add metadata
        results['broadcast_file'] = str(broadcast_file)
        results['broadcast_duration'] = broadcast_duration
        results['detection_method'] = self.detection_method
        results['confidence_threshold'] = self.confidence_threshold
        
        return results
    
    def _detect_in_audio(
        self,
        broadcast_audio: np.ndarray,
        ad_ids: List[str]
    ) -> Dict:
        """
        Detect ads in loaded audio array.
        
        Args:
            broadcast_audio: Broadcast audio array
            ad_ids: List of ad IDs to search for
            
        Returns:
            Detection results dictionary
        """
        all_detections = []
        
        for ad_id in ad_ids:
            logger.info(f"Searching for ad: {ad_id}")
            
            ref_data = self.reference_ads[ad_id]
            ref_audio = ref_data['audio']
            
            # Perform detection based on method
            if self.detection_method == 'cross_correlation':
                matches = self.matcher.find_matches_cross_correlation(
                    ref_audio,
                    broadcast_audio,
                    threshold=self.confidence_threshold
                )
            
            elif self.detection_method == 'spectral':
                matches = self.matcher.find_matches_spectral(
                    ref_audio,
                    broadcast_audio,
                    threshold=self.confidence_threshold
                )
            
            elif self.detection_method == 'dtw':
                matches = self.matcher.find_matches_dtw(
                    ref_audio,
                    broadcast_audio,
                    threshold=self.confidence_threshold
                )
            
            elif self.detection_method == 'combined':
                matches = self.matcher.find_matches_combined(
                    ref_audio,
                    broadcast_audio,
                    methods=['cross_correlation', 'spectral'],
                    vote_threshold=1
                )
            
            elif self.detection_method == 'fingerprint':
                matches = self._detect_using_fingerprints(
                    ref_data['fingerprint'],
                    broadcast_audio
                )
            
            else:
                raise ValueError(f"Unknown detection method: {self.detection_method}")
            
            # Add ad_id to each match
            for match in matches:
                match['ad_id'] = ad_id
                match['ad_duration'] = ref_data['duration']
            
            all_detections.extend(matches)
            logger.info(f"Found {len(matches)} occurrences of ad '{ad_id}'")
        
        # Sort by time
        all_detections.sort(key=lambda x: x['start_time'])
        
        return {
            'detections': all_detections,
            'total_detections': len(all_detections),
            'ads_found': list(set([d['ad_id'] for d in all_detections]))
        }
    
    def _detect_in_chunks(
        self,
        broadcast_file: Union[str, Path],
        ad_ids: List[str],
        chunk_duration: float
    ) -> Dict:
        """
        Detect ads by processing broadcast in chunks.
        
        Args:
            broadcast_file: Path to broadcast file
            ad_ids: List of ad IDs to search for
            chunk_duration: Duration of each chunk in seconds
            
        Returns:
            Detection results dictionary
        """
        broadcast_duration = self.audio_processor.get_audio_duration(broadcast_file)
        num_chunks = int(np.ceil(broadcast_duration / chunk_duration))
        
        logger.info(f"Processing broadcast in {num_chunks} chunks")
        
        all_detections = []
        
        for chunk_idx in range(num_chunks):
            offset = chunk_idx * chunk_duration
            duration = min(chunk_duration, broadcast_duration - offset)
            
            logger.info(f"Processing chunk {chunk_idx + 1}/{num_chunks} (offset: {offset:.2f}s)")
            
            # Load chunk
            chunk_audio, _ = self.audio_processor.load_audio(
                broadcast_file,
                offset=offset,
                duration=duration
            )
            
            # Detect in chunk
            chunk_results = self._detect_in_audio(chunk_audio, ad_ids)
            
            # Adjust timestamps
            for detection in chunk_results['detections']:
                detection['start_time'] += offset
                detection['end_time'] += offset
            
            all_detections.extend(chunk_results['detections'])
        
        # Sort by time
        all_detections.sort(key=lambda x: x['start_time'])
        
        return {
            'detections': all_detections,
            'total_detections': len(all_detections),
            'ads_found': list(set([d['ad_id'] for d in all_detections]))
        }
    
    def _detect_using_fingerprints(
        self,
        ref_fingerprint: Dict,
        broadcast_audio: np.ndarray
    ) -> List[Dict]:
        """
        Detect using fingerprint matching.
        
        Args:
            ref_fingerprint: Reference fingerprint
            broadcast_audio: Broadcast audio
            
        Returns:
            List of matches
        """
        # Segment broadcast
        ref_duration = ref_fingerprint['duration']
        segments = self.audio_processor.segment_audio(
            broadcast_audio,
            segment_duration=ref_duration,
            overlap=0.5
        )
        
        matches = []
        
        for segment in segments:
            # Create fingerprint for segment
            seg_fingerprint = self.fingerprinter.create_fingerprint(
                segment['audio'],
                method=ref_fingerprint['method']
            )
            
            # Compare fingerprints
            is_match, similarity = self.fingerprinter.compare_fingerprints(
                ref_fingerprint,
                seg_fingerprint,
                threshold=self.confidence_threshold
            )
            
            if is_match:
                matches.append({
                    'start_time': segment['start_time'],
                    'end_time': segment['end_time'],
                    'duration': segment['duration'],
                    'confidence': similarity,
                    'method': 'fingerprint'
                })
        
        return matches
    
    def generate_report(
        self,
        detection_results: Dict,
        output_file: Optional[Union[str, Path]] = None,
        format: str = 'json'
    ) -> str:
        """
        Generate detection report.
        
        Args:
            detection_results: Results from detect_ads_in_broadcast()
            output_file: Path to save report (None = return string only)
            format: Report format ('json', 'csv', 'html', 'text')
            
        Returns:
            Report string
        """
        return self.report_generator.generate_report(
            detection_results,
            output_file=output_file,
            format=format
        )
    
    def get_detection_summary(self, detection_results: Dict) -> Dict:
        """
        Get summary statistics of detection results.
        
        Args:
            detection_results: Results from detect_ads_in_broadcast()
            
        Returns:
            Summary dictionary
        """
        detections = detection_results['detections']
        
        if not detections:
            return {
                'total_detections': 0,
                'unique_ads': 0,
                'total_ad_duration': 0.0,
                'ad_coverage_percentage': 0.0
            }
        
        # Calculate statistics
        total_ad_duration = sum(d['duration'] for d in detections)
        broadcast_duration = detection_results['broadcast_duration']
        
        # Per-ad statistics
        ad_stats = {}
        for ad_id in detection_results['ads_found']:
            ad_detections = [d for d in detections if d['ad_id'] == ad_id]
            ad_stats[ad_id] = {
                'count': len(ad_detections),
                'total_duration': sum(d['duration'] for d in ad_detections),
                'avg_confidence': np.mean([d['confidence'] for d in ad_detections]),
                'occurrences': [
                    {
                        'start_time': d['start_time'],
                        'end_time': d['end_time'],
                        'confidence': d['confidence']
                    }
                    for d in ad_detections
                ]
            }
        
        return {
            'total_detections': len(detections),
            'unique_ads': len(detection_results['ads_found']),
            'total_ad_duration': total_ad_duration,
            'ad_coverage_percentage': (total_ad_duration / broadcast_duration) * 100,
            'broadcast_duration': broadcast_duration,
            'per_ad_statistics': ad_stats
        }
