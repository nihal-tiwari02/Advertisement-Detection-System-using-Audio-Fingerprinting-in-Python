"""
Advanced example comparing different detection methods.
"""

import sys
from pathlib import Path
import time

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from ad_detector import AdDetector


def compare_methods():
    """Compare different detection methods."""
    
    # Reference ad and broadcast files
    ref_ad_file = Path('data/reference_ads/sample_ad.wav')
    broadcast_file = Path('data/broadcasts/sample_broadcast.wav')
    
    if not ref_ad_file.exists() or not broadcast_file.exists():
        print("Error: Required audio files not found.")
        print(f"  Reference ad: {ref_ad_file}")
        print(f"  Broadcast: {broadcast_file}")
        return
    
    # Methods to compare
    methods = [
        'cross_correlation',
        'spectral',
        'dtw',
        'combined'
    ]
    
    results_comparison = {}
    
    print("Comparing detection methods...")
    print("=" * 70)
    
    for method in methods:
        print(f"\nTesting method: {method}")
        print("-" * 70)
        
        # Initialize detector with current method
        detector = AdDetector(
            sample_rate=22050,
            detection_method=method,
            confidence_threshold=0.65
        )
        
        # Load reference ad
        detector.load_reference_ad('test_ad', ref_ad_file)
        
        # Run detection with timing
        start_time = time.time()
        results = detector.detect_ads_in_broadcast(broadcast_file)
        elapsed_time = time.time() - start_time
        
        # Get summary
        summary = detector.get_detection_summary(results)
        
        # Store results
        results_comparison[method] = {
            'detections': summary['total_detections'],
            'time': elapsed_time,
            'results': results
        }
        
        # Display results
        print(f"Detections found: {summary['total_detections']}")
        print(f"Processing time: {elapsed_time:.2f}s")
        
        if summary['total_detections'] > 0:
            avg_confidence = sum(d['confidence'] for d in results['detections']) / len(results['detections'])
            print(f"Average confidence: {avg_confidence:.3f}")
    
    # Summary comparison
    print("\n" + "=" * 70)
    print("COMPARISON SUMMARY")
    print("=" * 70)
    print(f"{'Method':<20} {'Detections':<15} {'Time (s)':<15} {'Avg Confidence':<15}")
    print("-" * 70)
    
    for method, data in results_comparison.items():
        detections = data['detections']
        time_taken = data['time']
        
        if detections > 0:
            avg_conf = sum(d['confidence'] for d in data['results']['detections']) / detections
        else:
            avg_conf = 0.0
        
        print(f"{method:<20} {detections:<15} {time_taken:<15.2f} {avg_conf:<15.3f}")
    
    print("\nRecommendation:")
    print("- 'cross_correlation': Fastest, good for exact matches")
    print("- 'spectral': Good balance of speed and accuracy")
    print("- 'dtw': Best for audio with tempo variations")
    print("- 'combined': Most robust, highest accuracy")


if __name__ == '__main__':
    compare_methods()
