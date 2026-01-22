# Detection Reports

Generated detection reports will be saved in this directory.

## Report Formats

### JSON (.json)
Structured data format suitable for:
- Further programmatic processing
- Database import
- API responses

### CSV (.csv)
Tabular format suitable for:
- Excel/spreadsheet analysis
- Database import
- Simple data analysis

### HTML (.html)
Interactive visual report suitable for:
- Human review
- Presentations
- Client reporting
- Web display

### Text (.txt)
Plain text format suitable for:
- Terminal viewing
- Log files
- Email reports
- Simple archival

## Example Reports

Reports are automatically named with timestamps or can be custom named:

```bash
reports/
├── detection_report_2024-01-15_14-30.json
├── detection_report_2024-01-15_14-30.csv
├── detection_report_2024-01-15_14-30.html
└── detection_report_2024-01-15_14-30.txt
```

## Report Contents

Each report contains:
- Broadcast file information
- Detection method used
- Total number of detections
- Individual detection details:
  - Ad ID
  - Start time
  - End time
  - Duration
  - Confidence score
  - Detection method
- Summary statistics
- Processing metadata
