import numpy as np
import librosa

def extract_mfcc_features(
    y: np.ndarray,
    sr: int = 16000,
    n_mfcc: int = 13,
    win_length: float = 0.025,
    hop_length: float = 0.010
): 
    n_fft = int(sr * win_length)
    hop = int(sr * hop_length)

    mfcc = librosa.feature.mfcc(
        y=y,
        sr=sr,
        n_mfcc=n_mfcc,
        n_fft=n_fft,
        hop_length=hop
    )

    delta = librosa.feature.delta(mfcc)
    delta2 = librosa.feature.delta(mfcc, order=2)

    return {
        'mfcc': mfcc,
        'delta': delta,
        'delta2': delta2,
        'combined': np.vstack([mfcc, delta, delta2])
    }


def collect_mfcc_components(feature_dicts, digit_list, target_digit):
    mfcc1 = []
    mfcc2 = []

    for feats, dig in zip(feature_dicts, digit_list):
        if dig == target_digit:
            mfcc = feats["mfcc"]
            mfcc1.extend(mfcc[0,:])
            mfcc2.extend(mfcc[1,:])

    return (mfcc1, mfcc2)

def extract_mfsc_features(y, sr=16000, n_mels=13, win_length=0.025, hop_length=0.010):
    n_fft = int(sr * win_length)
    hop = int(sr * hop_length)

    mel_spec = librosa.feature.melspectrogram(
        y=y,
        sr=sr,
        n_fft=n_fft,
        hop_length=hop,
        n_mels=n_mels,
        power=2.0
    )

    log_mel = librosa.power_to_db(mel_spec, ref=np.max)
    return log_mel

def aggregate_feature_vector(mfcc_dict):
    combined = mfcc_dict["combined"] 

    means = np.mean(combined, axis=1)
    stds = np.std(combined, axis=1)

    return np.concatenate([means, stds], axis=0)
