from typing import Tuple

import numpy as np
import pytest

from derotation.analysis.bayesian_optimization import BO_for_derotation
from derotation.simulate.line_scanning_microscope import Rotator
from derotation.simulate.synthetic_data import SyntheticData


@pytest.mark.parametrize("center_of_rotation_offset", [(-6, 1), (1, -6)])
def test_bayesian_optimization_finds_known_center(
    center_of_rotation_offset: Tuple[int, int], tmp_path
):
    """Bayesian optimization should find the center of rotation of a
    synthetic movie rotated around a known, shifted center.

    The movie has two sparse cells and rotates in steps of 10 degrees,
    so the mean image at each angle shows the same bright cell, which is
    what the metric relies on. The search starts from the image center,
    6 pixels away from the true center.
    """
    s_data = SyntheticData(center_of_rotation_offset=center_of_rotation_offset)
    s_data.image = s_data.create_sample_image_with_cells()
    image_stack = s_data.create_image_stack()
    rot_deg_line, _ = s_data.create_rotation_angles(image_stack.shape)

    rotator = Rotator(
        rot_deg_line, image_stack, center_offset=center_of_rotation_offset
    )
    rotated_stack = rotator.rotate_by_line()

    num_frames, num_lines, _ = rotated_stack.shape
    rot_deg_frame = rot_deg_line[::num_lines][:num_frames]

    image_center = (num_lines // 2, num_lines // 2)
    maximum = BO_for_derotation(
        rotated_stack,
        rot_deg_line,
        rot_deg_frame,
        blank_pixels_value=0,
        center=image_center,
        delta=10,
        init_points=10,
        n_iter=40,
        debug_plots_folder=tmp_path,
    ).optimize()

    # The rotator stores the center as (row, column), the derotation
    # takes it as (x, y)
    true_center = rotator.post_homography_center[::-1]
    found_center = np.array(
        [int(maximum["params"]["x"]), int(maximum["params"]["y"])]
    )

    assert np.linalg.norm(found_center - true_center) <= 2
