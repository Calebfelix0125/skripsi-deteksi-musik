import numpy as np
from ml.config.schema import PreprocessConfig
from ml.data.segmenter import segment_audio, segment_offsets

CFG = PreprocessConfig(lowpass_hz=15000)


def test_segment_count_is_constant_regardless_of_duration():
    """INTI kontrol shortcut durasi."""
    for dur in (20, 60, 180, 480):
        y = np.zeros(int(dur * CFG.sample_rate), dtype=np.float32)
        assert segment_audio(y, CFG).shape == (4, CFG.segment_samples)


def test_too_short_returns_empty_not_padded():
    """TIDAK ADA zero-padding: silence adalah shortcut terdokumentasi."""
    y = np.zeros(int(10 * CFG.sample_rate), dtype=np.float32)
    assert segment_audio(y, CFG).shape[0] == 0


def test_window_taken_from_centre():
    n = int(60 * CFG.sample_rate)
    offs = segment_offsets(n, CFG)
    win = int(CFG.window_sec * CFG.sample_rate)
    assert offs[0].start_sample == (n - win) // 2
    assert offs[-1].end_sample - offs[0].start_sample == win


def test_segments_are_contiguous_and_non_overlapping():
    offs = segment_offsets(int(60 * CFG.sample_rate), CFG)
    for a, b in zip(offs[:-1], offs[1:]):
        assert a.end_sample == b.start_sample
