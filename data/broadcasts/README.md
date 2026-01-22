# Broadcast Recordings

Place your radio broadcast recording files in this directory.

## Supported Formats

- WAV (.wav)
- MP3 (.mp3)
- FLAC (.flac)
- OGG (.ogg)
- M4A (.m4a)

## File Characteristics

- **Duration**: Any length (minutes to hours)
- **Sample Rate**: 16 kHz or higher
- **Channels**: Mono or stereo
- **Quality**: Higher quality improves detection accuracy

## Processing Large Files

For broadcasts longer than 30 minutes, the system will automatically process them in chunks to optimize memory usage:

```python
results = detector.detect_ads_in_broadcast(
    'long_broadcast.wav',
    chunk_duration=300  # 5-minute chunks
)
```

## File Naming Suggestions

Use descriptive names with dates/times:
- `station_name_YYYY-MM-DD_HH-MM.wav`
- `morning_show_2024-01-15.mp3`
- `evening_broadcast_jan_15.wav`

## Example

```bash
broadcasts/
├── radio_station_2024-01-15_06-00_to_09-00.wav
├── afternoon_broadcast_2024-01-15.mp3
└── overnight_recording.wav
```
