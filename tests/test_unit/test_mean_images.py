import logging

import numpy as np

from derotation.analysis.mean_images import calculate_mean_images


def test_mean_images_skip_angles_with_no_frames(caplog):
    rng = np.random.default_rng(0)
    image_stack = rng.random((181, 8, 8))
    # the rotation only covers 0 to 180 degrees
    rot_deg_frame = np.arange(0, 181, 1.0)

    with caplog.at_level(logging.WARNING):
        mean_images = calculate_mean_images(image_stack, rot_deg_frame)

    # one mean image for each of 10, 20, ..., 180 degrees
    assert mean_images.shape == (18, 8, 8)
    assert not np.isnan(mean_images).any()
    np.testing.assert_allclose(mean_images[0], image_stack[10])
    assert "Angle 190 not found in the image stack" in caplog.text


def test_mean_images_bin_and_wrap_angles():
    image_stack = np.arange(6, dtype=float)[:, None, None] * np.ones((6, 2, 2))
    # -10 and 350 are the same orientation; 12 and 14 are within 5 of 10
    rot_deg_frame = np.array([-10.0, 350.0, 12.0, 14.0, 15.0, 3.0])

    mean_images = calculate_mean_images(
        image_stack, rot_deg_frame, tolerance=5
    )

    # bins 10 (frames 2, 3), 20 (frame 4) and 350 (frames 0, 1);
    # 3 degrees is in no bin
    assert mean_images.shape == (3, 2, 2)
    np.testing.assert_allclose(mean_images[:, 0, 0], [2.5, 4.0, 0.5])
