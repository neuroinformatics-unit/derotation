import os

import numpy as np
import pandas as pd
import pytest
import tifffile

from derotation.analysis.full_derotation_pipeline import FullPipeline
from derotation.config.load_config import load_config, update_config_paths
from derotation.sample_data import fetch_data

DATASETS = {
    # the data used in examples/pipeline_with_real_data.py
    "example": (
        "rotation_sample.tif",
        "analog_signals.npy",
        "stimulus_randperm.csv",
    ),
    # the data used for figure 3 of the paper (~1.8 GB)
    "figure3": (
        "figure3/rotated_stack.tif",
        "figure3/analog_signals.bin",
        "figure3/stimlus_random_permutations.mat",
    ),
}


@pytest.mark.parametrize(
    "dataset",
    [
        "example",
        pytest.param(
            "figure3",
            marks=pytest.mark.skipif(
                os.environ.get("DEROTATION_RUN_SLOW") != "1",
                reason="1.8 GB of data, ~4 min and ~3.6 GB of memory; "
                "set DEROTATION_RUN_SLOW=1 to run",
            ),
        ),
    ],
)
def test_full_pipeline_end_to_end(dataset, tmp_path):
    """Run ``FullPipeline`` from start to finish on real data and check
    that it writes its outputs and that the derotation is good: the
    most-detected blob should stay in place across the mean images by
    angle (a few pixels; several hundred without derotation).
    """
    tif, aux, randperm = DATASETS[dataset]
    config = update_config_paths(
        config=load_config(),
        tif_path=str(fetch_data(tif)),
        aux_path=str(fetch_data(aux)),
        stim_randperm_path=str(fetch_data(randperm)),
        output_folder=str(tmp_path),
    )

    pipeline = FullPipeline(config)
    pipeline()

    derotated = tifffile.imread(f"{pipeline.file_saving_path_with_name}.tif")
    assert derotated.shape == pipeline.image_stack.shape

    table = pd.read_csv(f"{pipeline.file_saving_path_with_name}.csv")
    assert len(table) == pipeline.num_frames

    #  the metric is a range (y plus x) over the mean images, so it grows
    #  with their number: allow 5 px of scatter per axis, scaled by the
    #  expected range of that many normal samples
    n = len(pipeline.mean_images)
    rng = np.random.default_rng(0)
    expected_range = np.ptp(rng.standard_normal((10000, n)), axis=1).mean()
    assert pipeline.metric < 2 * 5 * expected_range
