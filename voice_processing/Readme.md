# Voice Processing

This module converts raw speech into clean, structured speaker embeddings for speech synthesis.

## Pipeline Overview

1. Audio Loading
2. Noise Removal
3. Feature Extraction
4. Speaker Encoder

**Final output**: `speaker_embedding`

## Audio Loading

This stage reads the input audio file and converts it into a standard waveform format.

- Library: `PySoundFile`
- Supported formats: `wav`, `mp3`, `flac`, `m4a`
- Preferred format: `wav`
- Target sample rate: `16000 Hz`
- Target channels: `Mono`
- Bit depth: `16-bit PCM`

**Input**:
```json
{
  "audio_file": "path/to/audio.wav"
}
```

**Output**:
```json
{
  "waveform": raw_waveform,
  "sample_rate": 16000
}
```

## Noise Removal

This stage cleans the waveform and prepares it for feature extraction.

- Convert to mono
- Resample to `16000 Hz`
- Normalize audio level to `-1 dB`
- Detect speech segments using Silero VAD
- Reduce noise using DeepFilterNet 3
- Remove echo and apply bandpass filter `80 Hz` to `7600 Hz`
- Apply quality thresholds: reject audio below `15 dB`, accept above `20 dB`

**Input**:
```json
{
  "waveform": raw_waveform,
  "sample_rate": 44100
}
```

**Output**:
```json
{
  "waveform": clean_waveform,
  "sample_rate": 16000,
  "duration": 58.2
}
```

## Feature Extraction

This step extracts acoustic features used by the speaker encoder and synthesis models.

- Log Mel spectrogram
- MFCC features (13 coefficients)
- Pitch estimated by CREPE Tiny
- RMS energy
- Prosody metrics: speech rate, pitch variance, pause ratio, energy variance, pitch contour

**Input**:
```json
{
  "waveform": clean_waveform,
  "sample_rate": 16000
}
```

**Output**:
```json
{
  "waveform": clean_waveform,
  "mel_spectrogram": mel,
  "mfcc": mfcc,
  "pitch": pitch,
  "energy": energy,
  "prosody": prosody,
  "sample_rate": 16000
}
```

## Speaker Encoder

Generates a speaker embedding that represents the voice identity.

- Model: `ECAPA-TDNN`
- Embedding size: `512`
- Validates audio quality and duration
- Processes overlapping audio chunks for stable embeddings
- Uses attentive statistics pooling and L2 normalization
- Produces speaker profile estimates and confidence score

**Input**:
```json
{
  "waveform": clean_waveform,
  "mel_spectrogram": mel
}
```

**Output**:
```json
{
  "speaker_embedding": [...],
  "dimension": 512,
  "speaker_profile": {
    "estimated_gender": "Male",
    "estimated_pitch_range": [110, 145],
    "speaking_rate": "Normal",
    "accent": "Indian English",
    "voice_quality": "Clear"
  },
  "confidence": 0.98
}
```

## Notes

- Clean audio and consistent sample quality improve speaker embedding reliability.
- The output embedding is used by the speech generation pipeline to clone the target voice.
- Keep audio segments long enough for stable speaker extraction, preferably several seconds of natural speech.
