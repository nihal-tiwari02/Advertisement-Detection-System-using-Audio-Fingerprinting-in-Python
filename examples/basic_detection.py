"""
Basic example demonstrating how to use the ad detection system.
"""

from pathlib import Path
from ad_detector import AdDetector

def main():
    # Initialize detector
    print("Initializing Advertisement Detector...")
    detector = AdDetector(
        sample_rate=22050,
        detection_method='combined',  # Use combined method for best results
        confidence_threshold=0.7
    )
    
    # Load reference advertisements
    print("\nLoading reference advertisements...")
    reference_dir = Path('data/reference_ads')
    
    # Option 1: Load all ads from directory
    if reference_dir.exists():
        detector.load_multiple_reference_ads(reference_dir)
    else:
        print(f"Reference directory not found: {reference_dir}")
        print("Please create the directory and add reference ad audio files.")
        return
    
    # Option 2: Load individual ads
    # detector.load_reference_ad('ad_001', 'data/reference_ads/commercial_1.wav')
    # detector.load_reference_ad('ad_002', 'data/reference_ads/commercial_2.wav')
    
    # Detect ads in broadcast
    print("\nDetecting advertisements in broadcast...")
    broadcast_file = Path('data/broadcasts/broadcast_recording.wav')
    
    if not broadcast_file.exists():
        print(f"Broadcast file not found: {broadcast_file}")
        print("Please provide a broadcast recording to analyze.")
        return
    
    # Run detection
    results = detector.detect_ads_in_broadcast(
        broadcast_file,
        chunk_duration=300  # Process in 5-minute chunks for large files
    )
    
    # Display summary
    print("\n" + "="*70)
    print("DETECTION RESULTS")
    print("="*70)
    
    summary = detector.get_detection_summary(results)
    print(f"\nTotal detections: {summary['total_detections']}")
    print(f"Unique ads found: {summary['unique_ads']}")
    print(f"Total ad duration: {summary['total_ad_duration']:.2f}s")
    print(f"Ad coverage: {summary['ad_coverage_percentage']:.2f}%")
    
    # Display per-ad statistics
    if summary['per_ad_statistics']:
        print("\nPer-Ad Statistics:")
        print("-" * 70)
        for ad_id, stats in summary['per_ad_statistics'].items():
            print(f"\n{ad_id}:")
            print(f"  Occurrences: {stats['count']}")
            print(f"  Total duration: {stats['total_duration']:.2f}s")
            print(f"  Avg confidence: {stats['avg_confidence']:.3f}")
    
    # Generate reports
    print("\nGenerating reports...")
    reports_dir = Path('data/reports')
    reports_dir.mkdir(parents=True, exist_ok=True)
    
    # JSON report
    detector.generate_report(
        results,
        output_file=reports_dir / 'detection_report.json',
        format='json'
    )
    
    # CSV report
    detector.generate_report(
        results,
        output_file=reports_dir / 'detection_report.csv',
        format='csv'
    )
    
    # HTML report
    detector.generate_report(
        results,
        output_file=reports_dir / 'detection_report.html',
        format='html'
    )
    
    # Text report
    detector.generate_report(
        results,
        output_file=reports_dir / 'detection_report.txt',
        format='text'
    )
    
    print(f"\nReports saved to: {reports_dir}")
    print("\nDone!")


if __name__ == '__main__':
    main()
