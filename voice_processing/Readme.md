=======================================
Audio Processing
---------------------------------------
1. Audio Loading
2. Noise Removal
3. Feature Extraction
4. Speaker Encoder

Return : Speaker Embeddings 
=======================================



=======================================
Audio Loading 
---------------------------------------
library : PySoundFile

Supported Formats:
- wav
- mp3
- flac
- m4a

Preferred Format:
wav

Target Sample Rate:
16000 Hz

Target Channels:
Mono

Bit Depth:
16-bit PCM
---------------------------------------

input : audio file

output : 
{
    "waveform": raw_waveform,
    "sample_rate": 16000
}


=======================================
Noise Removal
---------------------------------------
✔ Convert Mono  - Channels = 1

✔ Resample - 16000 Hz

✔ Normalize - Target Peak = -1 dB

✔ Voice Activity Detection - Silero VAD model ( Threshold : 0.5, Minimum speech: 300ms, Minimum silence: 150ms)

✔ Noise Reduction - DeepFilterNet 3 (model)

✔ Echo Removal

✔ Bandpass Filter - 80 Hz  -> 7600 Hz (Speech only)

Speech Quality Score - (Reject if <15 dB) (Accept >20 dB)

---------------------------------------
input:
{
    "waveform": raw_waveform,
    "sample_rate": 44100
}

output : 
{
    "waveform": clean_waveform,
    "sample_rate": 16000,
    "duration": 58.2
}



=============================================
Feature Extraction 
--------------------------------------------
✔ Log Mel Spectrogram

✔ MFCC - 13 coefficients only

✔ Pitch - CREPE Tiny model

✔ Energy - RMS Energy

✔ Prosody - calculate (Speech Rate, Pitch Std, Pause Ratio, Energy Variance, Pitch Contour)

--------------------------------------------
input :
{
    "waveform": clean_waveform,
    "sample_rate":16000
}

output :
{
    "waveform": clean_waveform,

    "mel_spectrogram": mel,

    "mfcc": mfcc,

    "pitch": pitch,

    "energy": energy,

    "prosody": prosody,

    "sample_rate":16000
}





=============================================
Speaker Encoder 
---------------------------------------------
model : ECAPA-TDNN (Embedding : 256)

✔ Validate Audio - Sample rate, Duration, Silent audio, Corrupted waveform

✔ Chunk Audio - 5 sec , 2 sec overlap

✔ Deep Neural Network 

✔ Pooling - Attentive Statistics Pooling

✔ Embedding Projection

✔ L2 Normalize

✔ Quality Estimation

---------------------------------------------
input : 
{
    "waveform": clean_waveform,

    "mel_spectrogram": mel
}

output :
{
    "speaker_embedding":[...],

    "dimension":512

    "speaker_profile": {
        "estimated_gender": "Male",
        "estimated_pitch_range": [110, 145],
        "speaking_rate": "Normal",
        "accent": "Indian English (confidence 0.82)",
        "voice_quality": "Clear"
    },
    "confidence": 0.98
}
    
==============================================

