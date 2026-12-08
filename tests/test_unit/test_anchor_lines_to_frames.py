import numpy as np
import pytest

from derotation.analysis.full_derotation_pipeline import (
    anchor_lines_to_frames,
)

NUM_LINES = 4
LINE_PERIOD = 10
FRAME_PERIOD = 50


def make_clocks(num_clocked_frames, lines_per_frame=NUM_LINES):
    frame_start = np.arange(num_clocked_frames) * FRAME_PERIOD
    line_start = np.concatenate(
        [f + 2 + np.arange(lines_per_frame) * LINE_PERIOD for f in frame_start]
    )
    return line_start, line_start + 8, frame_start, frame_start + 45


def test_keeps_the_lines_of_the_saved_frames():
    line_start, line_end, frame_start, frame_end = make_clocks(4)
    expected = line_start[: 3 * NUM_LINES]
    # a short pulse at the first frame tick, as when acquisition starts
    line_start = np.insert(line_start, 0, 0)
    line_end = np.insert(line_end, 0, 1)

    ls, le, fs, fe = anchor_lines_to_frames(
        line_start, line_end, frame_start, frame_end, 3, NUM_LINES
    )

    np.testing.assert_array_equal(ls, expected)
    np.testing.assert_array_equal(le, expected + 8)
    np.testing.assert_array_equal(fs, frame_start[:3])
    np.testing.assert_array_equal(fe, frame_end[:3])


def test_frame_with_missing_lines_raises():
    line_start, line_end, frame_start, frame_end = make_clocks(
        3, lines_per_frame=NUM_LINES - 1
    )
    with pytest.raises(ValueError, match="Frame 0 has fewer"):
        anchor_lines_to_frames(
            line_start, line_end, frame_start, frame_end, 3, NUM_LINES
        )


def test_fewer_frame_pulses_than_frames_raises():
    line_start, line_end, frame_start, frame_end = make_clocks(2)
    with pytest.raises(ValueError, match="fewer than the 3 frames"):
        anchor_lines_to_frames(
            line_start, line_end, frame_start, frame_end, 3, NUM_LINES
        )
