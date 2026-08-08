# Voice Mimicry

Voice Mimicry is a modular speech synthesis and speaker cloning project. It combines audio preprocessing, text-to-speech generation, and voice management to convert text into a target speaker's voice.

## Project Overview

- **Voice Processing**: Load audio, remove noise, extract features, and generate speaker embeddings.
- **Speech Generation**: Encode text, condition on speaker voice, generate mel spectrograms, and synthesize waveform audio.
- **Voice Management**: Store speaker profiles, verify consent, assess quality, and manage voice assets.

## Architecture

```
Audio Input
    │
    ▼
Noise Removal
    │
    ▼
Feature Extraction
    │
    ▼
Speaker Encoder
    │
    ▼
Speaker Embedding
      ┌─────────────────────────────┐
      │                             │
      ▼                             │
Text Input                          │
      │                             │
      ▼                             │
Text Encoder                        │
      │                             │
      ▼                             │
Text Embedding                      │
      │                             │
      └──────────────┬──────────────┘
                     ▼
               Acoustic Model
                     │
                     ▼
              Mel Spectrogram
                     │
                     ▼
                   Vocoder
                     │
                     ▼
                 Final Audio
```

## Services

### 1. Voice Processing

Processes raw input audio to produce a normalized speaker embedding.

- Audio Loading
- Noise Removal
- Feature Extraction
- Speaker Encoder

**Output**: `speaker_embedding`

### 2. Speech Generation

Transforms user text into natural audio using the target speaker voice.

- Text Encoder
- Acoustic Model (XTTS/OpenVoice)
- Vocoder

**Output**: `final audio`

### 3. Voice Management

Manages speaker metadata, quality checks, and generated voice assets.

- Speaker Embedding Database
- Consent Verification
- Audio Quality Checks
- Voice Fingerprint Matching
- Watermarking for generated audio

## API Architecture

### Upload Voice

`POST /upload_voice`

- Accepts a voice sample
- Creates or updates a speaker profile
- Stores the speaker embedding

### Generate Speech

`POST /generate`

Request body:

```json
{
  "speaker_id": "<speaker_id>",
  "text": "Your text here"
}
```

Response: generated audio for the requested speaker.

## Database Model

Each speaker entry stores:

- `speaker_id`
- `embedding`
- `language`
- `accent`
- `quality`

Example:

```json
{
  "speaker_id": "speaker_123",
  "embedding": [...],
  "language": "English",
  "accent": "Indian English",
  "quality": "high"
}
```

## Installation

Install dependencies using:

```bash
pip install -r requirements.txt
```

## Notes

- The project is designed for offline and configurable speech synthesis.
- `config.yaml` configures runtime settings such as device selection.

---

*For module-specific details, see `voice_mgmt/Readme.md` and `voice_processing/Readme.md`.*
