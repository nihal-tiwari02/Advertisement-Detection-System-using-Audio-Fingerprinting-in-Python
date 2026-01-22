# Reference Advertisements

Place your reference advertisement audio files in this directory.

## Supported Formats

- WAV (.wav)
- MP3 (.mp3)
- FLAC (.flac)
- OGG (.ogg)
- M4A (.m4a)

## File Naming

Use descriptive names for your reference ads:
- `commercial_brand_product_v1.wav`
- `ad_campaign_name_15sec.wav`
- `promo_event_name.mp3`

## Audio Quality Requirements

- **Sample Rate**: 16 kHz or higher (22.05 kHz or 44.1 kHz recommended)
- **Bit Depth**: 16-bit or higher
- **Channels**: Mono or stereo (will be converted to mono)
- **Format**: Uncompressed (WAV) or high-quality compressed (320kbps MP3)

## Preprocessing Tips

1. **Trim Silence**: Remove silence at start and end of file
2. **Normalize Volume**: Ensure consistent volume levels
3. **Clean Audio**: Remove noise if possible
4. **Duration**: Typical ad duration 15-60 seconds

## Example

```bash
reference_ads/
├── coca_cola_summer_campaign.wav
├── nike_shoe_promo_30sec.wav
├── local_business_ad.mp3
└── radio_station_jingle.wav
```
