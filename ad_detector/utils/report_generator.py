"""
Report generator for creating detection reports in various formats.
"""

import json
import csv
from pathlib import Path
from typing import Dict, Union, Optional
from datetime import datetime
import logging

logger = logging.getLogger(__name__)


class ReportGenerator:
    """Generate detection reports in various formats."""
    
    def generate_report(
        self,
        detection_results: Dict,
        output_file: Optional[Union[str, Path]] = None,
        format: str = 'json'
    ) -> str:
        """
        Generate detection report.
        
        Args:
            detection_results: Detection results dictionary
            output_file: Output file path (None = return string only)
            format: Report format ('json', 'csv', 'html', 'text')
            
        Returns:
            Report string
        """
        if format == 'json':
            report = self._generate_json_report(detection_results)
        elif format == 'csv':
            report = self._generate_csv_report(detection_results)
        elif format == 'html':
            report = self._generate_html_report(detection_results)
        elif format == 'text':
            report = self._generate_text_report(detection_results)
        else:
            raise ValueError(f"Unknown report format: {format}")
        
        # Save to file if specified
        if output_file:
            output_path = Path(output_file)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            
            with open(output_path, 'w', encoding='utf-8') as f:
                f.write(report)
            
            logger.info(f"Report saved to: {output_path}")
        
        return report
    
    def _generate_json_report(self, detection_results: Dict) -> str:
        """Generate JSON report."""
        # Add timestamp
        report_data = {
            'generated_at': datetime.now().isoformat(),
            **detection_results
        }
        
        return json.dumps(report_data, indent=2, default=str)
    
    def _generate_csv_report(self, detection_results: Dict) -> str:
        """Generate CSV report."""
        import io
        
        output = io.StringIO()
        writer = csv.writer(output)
        
        # Write header
        writer.writerow([
            'Ad ID',
            'Start Time (s)',
            'End Time (s)',
            'Duration (s)',
            'Confidence',
            'Detection Method'
        ])
        
        # Write detections
        for detection in detection_results['detections']:
            writer.writerow([
                detection['ad_id'],
                f"{detection['start_time']:.2f}",
                f"{detection['end_time']:.2f}",
                f"{detection['duration']:.2f}",
                f"{detection['confidence']:.4f}",
                detection.get('method', 'unknown')
            ])
        
        return output.getvalue()
    
    def _generate_html_report(self, detection_results: Dict) -> str:
        """Generate HTML report."""
        html = f"""
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Advertisement Detection Report</title>
    <style>
        body {{
            font-family: Arial, sans-serif;
            max-width: 1200px;
            margin: 0 auto;
            padding: 20px;
            background-color: #f5f5f5;
        }}
        .header {{
            background-color: #2c3e50;
            color: white;
            padding: 20px;
            border-radius: 5px;
            margin-bottom: 20px;
        }}
        .summary {{
            background-color: white;
            padding: 20px;
            border-radius: 5px;
            margin-bottom: 20px;
            box-shadow: 0 2px 4px rgba(0,0,0,0.1);
        }}
        .summary-item {{
            display: inline-block;
            margin: 10px 20px 10px 0;
        }}
        .summary-label {{
            font-weight: bold;
            color: #2c3e50;
        }}
        table {{
            width: 100%;
            background-color: white;
            border-collapse: collapse;
            box-shadow: 0 2px 4px rgba(0,0,0,0.1);
            border-radius: 5px;
            overflow: hidden;
        }}
        th {{
            background-color: #3498db;
            color: white;
            padding: 12px;
            text-align: left;
        }}
        td {{
            padding: 10px 12px;
            border-bottom: 1px solid #ecf0f1;
        }}
        tr:hover {{
            background-color: #f8f9fa;
        }}
        .confidence {{
            display: inline-block;
            padding: 4px 8px;
            border-radius: 3px;
            font-weight: bold;
        }}
        .confidence-high {{
            background-color: #2ecc71;
            color: white;
        }}
        .confidence-medium {{
            background-color: #f39c12;
            color: white;
        }}
        .confidence-low {{
            background-color: #e74c3c;
            color: white;
        }}
        .footer {{
            margin-top: 20px;
            text-align: center;
            color: #7f8c8d;
            font-size: 0.9em;
        }}
    </style>
</head>
<body>
    <div class="header">
        <h1>Advertisement Detection Report</h1>
        <p>Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</p>
    </div>
    
    <div class="summary">
        <h2>Summary</h2>
        <div class="summary-item">
            <span class="summary-label">Broadcast File:</span> {detection_results.get('broadcast_file', 'N/A')}
        </div>
        <br>
        <div class="summary-item">
            <span class="summary-label">Broadcast Duration:</span> {detection_results.get('broadcast_duration', 0):.2f}s
        </div>
        <div class="summary-item">
            <span class="summary-label">Total Detections:</span> {detection_results.get('total_detections', 0)}
        </div>
        <div class="summary-item">
            <span class="summary-label">Unique Ads:</span> {len(detection_results.get('ads_found', []))}
        </div>
        <br>
        <div class="summary-item">
            <span class="summary-label">Detection Method:</span> {detection_results.get('detection_method', 'N/A')}
        </div>
        <div class="summary-item">
            <span class="summary-label">Confidence Threshold:</span> {detection_results.get('confidence_threshold', 0):.2f}
        </div>
    </div>
    
    <h2>Detections</h2>
    <table>
        <thead>
            <tr>
                <th>Ad ID</th>
                <th>Start Time</th>
                <th>End Time</th>
                <th>Duration</th>
                <th>Confidence</th>
                <th>Method</th>
            </tr>
        </thead>
        <tbody>
"""
        
        for detection in detection_results.get('detections', []):
            confidence = detection['confidence']
            if confidence >= 0.85:
                conf_class = 'confidence-high'
            elif confidence >= 0.7:
                conf_class = 'confidence-medium'
            else:
                conf_class = 'confidence-low'
            
            html += f"""
            <tr>
                <td>{detection['ad_id']}</td>
                <td>{self._format_time(detection['start_time'])}</td>
                <td>{self._format_time(detection['end_time'])}</td>
                <td>{detection['duration']:.2f}s</td>
                <td><span class="confidence {conf_class}">{confidence:.3f}</span></td>
                <td>{detection.get('method', 'N/A')}</td>
            </tr>
"""
        
        html += """
        </tbody>
    </table>
    
    <div class="footer">
        <p>Radio Advertisement Detection System</p>
    </div>
</body>
</html>
"""
        return html
    
    def _generate_text_report(self, detection_results: Dict) -> str:
        """Generate plain text report."""
        report = []
        report.append("=" * 70)
        report.append("ADVERTISEMENT DETECTION REPORT")
        report.append("=" * 70)
        report.append(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        report.append("")
        
        # Summary
        report.append("SUMMARY")
        report.append("-" * 70)
        report.append(f"Broadcast File:      {detection_results.get('broadcast_file', 'N/A')}")
        report.append(f"Broadcast Duration:  {detection_results.get('broadcast_duration', 0):.2f}s")
        report.append(f"Total Detections:    {detection_results.get('total_detections', 0)}")
        report.append(f"Unique Ads Found:    {len(detection_results.get('ads_found', []))}")
        report.append(f"Detection Method:    {detection_results.get('detection_method', 'N/A')}")
        report.append(f"Confidence Thresh:   {detection_results.get('confidence_threshold', 0):.2f}")
        report.append("")
        
        # Ads found
        if detection_results.get('ads_found'):
            report.append("ADS DETECTED: " + ", ".join(detection_results['ads_found']))
            report.append("")
        
        # Detections
        report.append("DETECTIONS")
        report.append("-" * 70)
        report.append(f"{'Ad ID':<15} {'Start Time':<12} {'End Time':<12} {'Duration':<10} {'Confidence':<12} {'Method':<15}")
        report.append("-" * 70)
        
        for detection in detection_results.get('detections', []):
            report.append(
                f"{detection['ad_id']:<15} "
                f"{self._format_time(detection['start_time']):<12} "
                f"{self._format_time(detection['end_time']):<12} "
                f"{detection['duration']:>8.2f}s "
                f"{detection['confidence']:>11.3f} "
                f"{detection.get('method', 'N/A'):<15}"
            )
        
        report.append("=" * 70)
        
        return "\n".join(report)
    
    @staticmethod
    def _format_time(seconds: float) -> str:
        """
        Format seconds as MM:SS.mmm
        
        Args:
            seconds: Time in seconds
            
        Returns:
            Formatted time string
        """
        minutes = int(seconds // 60)
        secs = seconds % 60
        return f"{minutes:02d}:{secs:06.3f}"
