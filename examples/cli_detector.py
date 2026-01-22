"""
Command-line interface for the ad detection system.
"""

import argparse
import sys
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from ad_detector import AdDetector


def main():
    parser = argparse.ArgumentParser(
        description='Detect advertisements in radio broadcast recordings'
    )
    
    parser.add_argument(
        '--broadcast',
        type=str,
        required=True,
        help='Path to broadcast audio file'
    )
    
    parser.add_argument(
        '--reference-dir',
        type=str,
        help='Directory containing reference advertisement audio files'
    )
    
    parser.add_argument(
        '--reference-file',
        type=str,
        action='append',
        help='Individual reference ad file (can be specified multiple times)'
    )
    
    parser.add_argument(
        '--method',
        type=str,
        default='combined',
        choices=['cross_correlation', 'spectral', 'dtw', 'combined', 'fingerprint'],
        help='Detection method to use (default: combined)'
    )
    
    parser.add_argument(
        '--threshold',
        type=float,
        default=0.7,
        help='Confidence threshold for detection (0.0-1.0, default: 0.7)'
    )
    
    parser.add_argument(
        '--output',
        type=str,
        default='detection_report',
        help='Output report filename prefix (default: detection_report)'
    )
    
    parser.add_argument(
        '--format',
        type=str,
        nargs='+',
        default=['json', 'html'],
        choices=['json', 'csv', 'html', 'text'],
        help='Report format(s) to generate (default: json html)'
    )
    
    parser.add_argument(
        '--chunk-duration',
        type=float,
        help='Process broadcast in chunks of this duration (seconds)'
    )
    
    parser.add_argument(
        '--sample-rate',
        type=int,
        default=22050,
        help='Sample rate for audio processing (default: 22050)'
    )
    
    parser.add_argument(
        '--verbose',
        action='store_true',
        help='Enable verbose output'
    )
    
    args = parser.parse_args()
    
    # Configure logging
    if args.verbose:
        import logging
        logging.basicConfig(level=logging.INFO)
    
    # Validate inputs
    broadcast_file = Path(args.broadcast)
    if not broadcast_file.exists():
        print(f"Error: Broadcast file not found: {broadcast_file}")
        sys.exit(1)
    
    # Initialize detector
    print("Initializing detector...")
    detector = AdDetector(
        sample_rate=args.sample_rate,
        detection_method=args.method,
        confidence_threshold=args.threshold
    )
    
    # Load reference ads
    print("Loading reference advertisements...")
    ads_loaded = 0
    
    if args.reference_dir:
        ref_dir = Path(args.reference_dir)
        if ref_dir.exists():
            detector.load_multiple_reference_ads(ref_dir)
            ads_loaded += len(detector.reference_ads)
        else:
            print(f"Warning: Reference directory not found: {ref_dir}")
    
    if args.reference_file:
        for ref_file in args.reference_file:
            ref_path = Path(ref_file)
            if ref_path.exists():
                ad_id = ref_path.stem
                detector.load_reference_ad(ad_id, ref_path)
                ads_loaded += 1
            else:
                print(f"Warning: Reference file not found: {ref_file}")
    
    if ads_loaded == 0:
        print("Error: No reference ads loaded. Use --reference-dir or --reference-file")
        sys.exit(1)
    
    print(f"Loaded {ads_loaded} reference ad(s)")
    
    # Run detection
    print(f"\nDetecting advertisements in: {broadcast_file.name}")
    print(f"Method: {args.method}")
    print(f"Threshold: {args.threshold}")
    
    results = detector.detect_ads_in_broadcast(
        broadcast_file,
        chunk_duration=args.chunk_duration
    )
    
    # Display summary
    summary = detector.get_detection_summary(results)
    
    print("\n" + "="*70)
    print("DETECTION RESULTS")
    print("="*70)
    print(f"Total detections: {summary['total_detections']}")
    print(f"Unique ads found: {summary['unique_ads']}")
    print(f"Total ad duration: {summary['total_ad_duration']:.2f}s")
    print(f"Ad coverage: {summary['ad_coverage_percentage']:.2f}%")
    
    if summary['per_ad_statistics']:
        print("\nDetections by Ad:")
        for ad_id, stats in summary['per_ad_statistics'].items():
            print(f"  {ad_id}: {stats['count']} occurrence(s), "
                  f"avg confidence: {stats['avg_confidence']:.3f}")
    
    # Generate reports
    print(f"\nGenerating reports...")
    
    # Create output directory
    output_dir = Path('data/reports')
    output_dir.mkdir(parents=True, exist_ok=True)
    
    for format_type in args.format:
        output_file = output_dir / f"{args.output}.{format_type}"
        detector.generate_report(
            results,
            output_file=output_file,
            format=format_type
        )
        print(f"  - {output_file}")
    
    print("\nDone!")


if __name__ == '__main__':
    main()
