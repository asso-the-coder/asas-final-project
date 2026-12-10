import numpy as np


def frame_signal(x, frame_len, hop, window="hann"):
    """Split a 1-D signal into overlapping (optionally windowed) frames.

    Returns an array of shape (n_frames, frame_len). The tail is zero-padded.
    """
    x = np.asarray(x, dtype=float)
    n_frames = 1 + max(0, int(np.ceil((len(x) - frame_len) / hop)))
    pad = (n_frames - 1) * hop + frame_len - len(x)
    x = np.pad(x, (0, max(0, pad)))
    idx = np.arange(frame_len)[None, :] + hop * np.arange(n_frames)[:, None]
    frames = x[idx]
    if window is not None:
        w = np.hanning(frame_len) if window == "hann" else np.asarray(window)
        frames = frames * w
    return frames
