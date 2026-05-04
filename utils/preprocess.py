# utils/preprocess.py

import numpy as np
import librosa

# ── Constants ─────────────────────────────────────────────────────────────────
N_MFCC      = 40       # Number of MFCC coefficients
DURATION    = 3        # Max audio duration in seconds
OFFSET      = 0.5      # Audio load offset in seconds


# ── SER Preprocessing ─────────────────────────────────────────────────────────
def preprocess_ser(audio_data, sample_rate):
    """
    Extract 40 MFCC features from raw audio waveform.
    
    Args:
        audio_data  : np.ndarray — raw audio waveform
        sample_rate : int        — sampling rate of the audio

    Returns:
        np.ndarray of shape (1, 40, 1) — ready for LSTM model input
    """
    # Trim or pad to fixed length (DURATION seconds)
    max_len = int(sample_rate * DURATION)
    if len(audio_data) > max_len:
        audio_data = audio_data[:max_len]
    elif len(audio_data) < max_len:
        audio_data = np.pad(audio_data, (0, max_len - len(audio_data)))

    # Extract MFCCs
    mfcc = librosa.feature.mfcc(y=audio_data, sr=sample_rate, n_mfcc=N_MFCC)
    mfcc = np.mean(mfcc.T, axis=0)                  # Shape: (40,)

    return mfcc.reshape(1, N_MFCC, 1)               # Shape: (1, 40, 1)


def preprocess_ser_from_file(filepath):
    """
    Load audio from file path and preprocess for inference.

    Args:
        filepath : str — path to audio file (.wav / .mp3)

    Returns:
        tuple: (processed_array of shape (1,40,1), raw_waveform, sample_rate)
    """
    y, sr = librosa.load(filepath, duration=DURATION, offset=OFFSET)
    X = preprocess_ser(y, sr)
    return X, y, sr