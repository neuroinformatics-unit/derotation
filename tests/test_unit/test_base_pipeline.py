from pathlib import Path

import numpy as np
import pytest
import tifffile

from derotation.analysis.base_pipeline import BasePipeline
from derotation.simulate.line_scanning_microscope import Rotator
from derotation.simulate.synthetic_data import SyntheticData


class ArrayPipeline(BasePipeline):
    """The smallest pipeline: an image stack and its angles, already in
    memory."""

    def __init__(self, image_stack, rot_deg_line, output_folder: Path):
        self._image_stack = image_stack
        self._rot_deg_line = rot_deg_line
        self._output_folder = output_folder
        super().__init__()

    def load_data(self):
        self.image_stack = self._image_stack
        self.file_saving_path_with_name = self._output_folder / "derotated"
        self.debug_plots_folder = self._output_folder / "debug_plots"
        self.init_points = 1
        self.n_iter = 1

    def compute_rotation_angles(self):
        self.rot_deg_line = self._rot_deg_line


def test_base_pipeline_cannot_be_instantiated():
    with pytest.raises(TypeError):
        BasePipeline()


def test_minimal_subclass_runs_end_to_end(tmp_path):
    #  a sinusoid from -360 to 360 degrees, with no frame held at any angle
    synthetic = SyntheticData(num_frames=36)
    image = synthetic.create_sample_image_with_cells()
    image = image + np.random.default_rng(0).normal(0, 5, image.shape)
    image_stack = np.array([image] * synthetic.num_frames)
    _, angles = synthetic.create_rotation_angles(image_stack.shape)
    rotated = Rotator(angles, image_stack).rotate_by_line()

    pipeline = ArrayPipeline(rotated, angles, tmp_path)
    pipeline()

    saved = tifffile.imread(tmp_path / "derotated.tif")
    assert saved.shape == rotated.shape
    assert len(pipeline.rot_deg_frame) == rotated.shape[0]
    #  exact angle matching would find only the 180 degree orientation; the
    #  10 degree bins, wrapped to 0-360, find 15 orientations
    assert len(pipeline.mean_images) == 15

    def correlation_with_original(stack):
        return np.mean(
            [np.corrcoef(f.ravel(), image.ravel())[0, 1] for f in stack]
        )

    assert correlation_with_original(saved) > correlation_with_original(
        rotated
    )
