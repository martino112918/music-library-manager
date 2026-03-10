import os

import librosa
import numpy as np


def load_extract(path: str) -> tuple[np.ndarray, int]:
    y, sr = librosa.load(path, mono=True, duration=120)
    return y, int(sr)


def extract_feature(
    y: np.ndarray, sr: int
) -> tuple[
    float,  # tempo
    float,  # rms
    float,  # spectral centroid
    np.ndarray,  # mfcc_mean (shape: [8])
    float,  # beat_strength
    float,  # beat_regularity
    np.ndarray,  # chroma_mean (shape: [12])
    float,  # harmonic_ratio
]:
    """extract the features of one music"""

    # tempo
    tempo = float(librosa.beat.beat_track(y=y, sr=sr)[0] % 200)

    # rms
    rms = np.mean(librosa.feature.rms(y=y))

    # spectral centroid
    centroid = np.mean(librosa.feature.spectral_centroid(y=y, sr=sr))

    # mfcc coefficient
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=8)
    mfcc_mean = np.mean(mfcc, axis=1)

    onset_env = librosa.onset.onset_strength(y=y, sr=sr)

    # kick importance
    beat_strength = np.mean(onset_env)

    # rythm regularity
    beat_regularity = np.std(onset_env)

    # tonal color
    chroma = librosa.feature.chroma_stft(y=y, sr=sr)
    chroma_mean = np.mean(chroma, axis=1)

    # harmony/ rythmic balance
    y_h, y_p = librosa.effects.hpss(y)
    harmonic_ratio = np.mean(np.abs(y_h)) / np.mean(np.abs(y_p))
    return (
        tempo,
        rms,
        centroid,
        mfcc_mean,
        beat_strength,
        beat_regularity,
        chroma_mean,
        harmonic_ratio,
    )
