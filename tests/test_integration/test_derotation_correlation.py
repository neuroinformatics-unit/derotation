import numpy as np
import pytest

from derotation.analysis.metrics import correlation_with_original
from derotation.derotate_by_line import derotate_an_image_array_line_by_line
from derotation.simulate.line_scanning_microscope import Rotator
from derotation.simulate.synthetic_data import SyntheticData


@pytest.mark.parametrize("speed", [0, 1, 10, 45])
@pytest.mark.parametrize("start_angle", [0, 45, 90, 180])
def test_derotated_frames_match_the_original(start_angle, speed):
    """Rotate a synthetic image line by line at a constant speed (degrees
    per frame), derotate it and check that every frame matches the image
    before rotation."""
    image = SyntheticData().create_sample_image_with_cells()
    num_frames = 8
    stack = np.stack([image] * num_frames)
    num_lines = num_frames * image.shape[0]
    angles = start_angle + speed * np.arange(num_lines) / image.shape[0]

    rotated = Rotator(angles, stack, blank_pixel_val=0).rotate_by_line()
    derotated = derotate_an_image_array_line_by_line(rotated, angles)

    assert correlation_with_original(image, derotated).min() > 0.95
