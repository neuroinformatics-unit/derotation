"""
``BasePipeline`` is the abstract parent of the derotation pipelines. It holds
the steps that do not depend on how the data were acquired: finding the image
offset, finding the center of rotation, derotating line by line, masking,
evaluating and saving. A subclass only has to load the image stack and
compute one rotation angle per scanned line.
"""

import logging
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Optional

import matplotlib.pyplot as plt
import numpy as np
from sklearn.mixture import GaussianMixture
from tifffile import imwrite

from derotation.analysis.bayesian_optimization import BO_for_derotation
from derotation.analysis.mean_images import calculate_mean_images
from derotation.analysis.metrics import ptd_of_most_detected_blob
from derotation.derotate_by_line import derotate_an_image_array_line_by_line


class BasePipeline(ABC):
    """Abstract base class for derotation pipelines.

    A subclass implements two methods:

    * ``load_data`` sets ``image_stack`` and any setting below that should
      not keep its default.
    * ``compute_rotation_angles`` sets ``rot_deg_line`` and, optionally,
      ``rot_deg_frame``.

    Calling the pipeline then finds the image offset, finds the center of
    rotation with Bayesian optimization, derotates the stack line by line,
    masks it, computes the mean image for each angle and a quality metric,
    and saves the result.

    The center of rotation search and the quality metric average the frames
    whose angle rounds to each multiple of 10 degrees, from 10 to 350, so
    the recording needs frames at those angles. To skip the search, override
    ``set_optimal_center`` with a method that keeps ``center_of_rotation``.

    Attributes
    ----------
    image_stack : np.ndarray
        Required. The raw image stack, shape ``(frames, lines, pixels)``,
        with lines in the order they were scanned.
    rot_deg_line : np.ndarray
        Required. The rotation angle in degrees at the time each line was
        scanned, one per line, shape ``(frames * lines,)``. See
        ``derotate_an_image_array_line_by_line`` for the sign convention.
    rot_deg_frame : np.ndarray, optional
        One rotation angle per frame, used to group frames into mean images.
        Defaults to the angle of the first line of each frame.
    center_of_rotation : tuple of float, optional
        The ``(x, y)`` pixel the sample rotates around. Defaults to the
        center of the image. It is the starting point of the Bayesian
        optimization.
    mask_diameter : int, optional
        Diameter of the circular mask applied to the derotated stack.
        Defaults to the shorter side of the image.
    file_saving_path_with_name : Path
        Where the derotated stack is saved, without the ``.tif`` extension.
        Defaults to ``derotated`` in the working directory.
    debugging_plots : bool
        Whether to save debugging plots. Defaults to ``False``.
    debug_plots_folder : Path
        Where debugging plots and the fitted center of rotation
        (``optimal_center_of_rotation.txt``) are saved. Defaults to
        ``debug_plots`` in the working directory.
    delta, init_points, n_iter : int
        Settings of the Bayesian optimization: how far from
        ``center_of_rotation`` to search, in pixels, the number of random
        starting points and the number of iterations. Default 7, 2 and 10.
    hooks : dict
        Optional plotting hooks passed to
        ``derotate_an_image_array_line_by_line``. Defaults to none.
    rotation_plane_angle, rotation_plane_orientation : float
        Angle and orientation of the rotation plane relative to the imaging
        plane, in degrees. Default 0, meaning the two planes are parallel.
    """

    image_stack: np.ndarray
    rot_deg_line: np.ndarray
    rot_deg_frame: Optional[np.ndarray] = None
    center_of_rotation = None
    mask_diameter: Optional[int] = None
    file_saving_path_with_name: Path = Path("derotated")
    debugging_plots: bool = False
    debug_plots_folder: Path = Path("debug_plots")
    delta: int = 7
    init_points: int = 2
    n_iter: int = 10
    hooks: Optional[dict] = None
    rotation_plane_angle = 0
    rotation_plane_orientation = 0

    def __init__(self):
        """Loads the data."""
        self.load_data()

    @abstractmethod
    def load_data(self):
        """Sets ``image_stack`` and any setting that should not keep its
        default value."""

    @abstractmethod
    def compute_rotation_angles(self):
        """Sets ``rot_deg_line`` and, optionally, ``rot_deg_frame``."""

    def __call__(self):
        """Execute the steps necessary to derotate the image stack
        from start to finish.
        """
        self.compute_rotation_angles()
        self.set_default_values()

        self.offset = self.find_image_offset(self.image_stack[0])
        self.set_optimal_center()

        rotated_images = self.derotate_frames_line_by_line()
        self.masked_image_volume = self.add_circle_mask(
            rotated_images, self.mask_diameter
        )
        self.mean_images = calculate_mean_images(
            self.masked_image_volume,
            self.rot_deg_frame,
            round_decimals=0,
        )
        self.metric = ptd_of_most_detected_blob(
            self.mean_images,
            plot=self.debugging_plots,
            debug_plots_folder=self.debug_plots_folder,
        )

        self.save(self.masked_image_volume)

    def set_default_values(self):
        """Fills in the optional attributes that a subclass did not set."""
        num_lines, num_pixels = self.image_stack.shape[1:3]
        if self.rot_deg_frame is None:
            self.rot_deg_frame = self.rot_deg_line[::num_lines]
        if self.center_of_rotation is None:
            self.center_of_rotation = (num_pixels // 2, num_lines // 2)
        if self.mask_diameter is None:
            self.mask_diameter = min(num_lines, num_pixels)
        if self.hooks is None:
            self.hooks = {}
        self.debug_plots_folder = Path(self.debug_plots_folder)

    @staticmethod
    def find_image_offset(img):
        """Find the "F0", also called "image offset" for a given image.

        Explanations: What is the image offset?
        The PMT (photo-multiplier tube) adds an arbitrary offset to the
        image that corresponds to 0 photons received. We can use a Gaussian
        Mixture Model to find this offset by assuming that it will be the
        smallest mean of the Gaussian components.

        Why do we need to find it?
        When we rotate the image, the pixels of the image that are not
        sampled will be filled with the offset is order to correctly express
        "0 photons received".

        Parameters
        ----------
        img : np.ndarray
            The image for which you want to find the offset.

        Returns
        -------
        float
            The offset.
        """
        gm = GaussianMixture(n_components=7, random_state=0).fit(
            img[0].reshape(-1, 1)
        )
        offset = np.min(gm.means_)
        return offset

    def set_optimal_center(self):
        """Checks if the optimal center of rotation is calculated.
        If it is not calculated, it will calculate it.
        """
        try:
            with open(
                self.debug_plots_folder / "optimal_center_of_rotation.txt", "r"
            ) as f:
                optimal_center = f.read()
                self.center_of_rotation = tuple(
                    map(float, optimal_center.split(":")[1].split(","))
                )
                logging.info("Optimal center of rotation read from file.")
        except FileNotFoundError:
            logging.info("Optimal center of rotation not found, calculating.")
            self.find_optimal_parameters()

    def find_optimal_parameters(self):
        """
        Finds the optimal parameters for the derotation.
        It calls the Bayesian Optimization algorithm implemented in
        ``BO_for_derotation``.
        """
        logging.info("Finding optimal parameters...")

        bo = BO_for_derotation(
            self.image_stack,
            self.rot_deg_line,
            self.rot_deg_frame,
            self.offset,
            self.center_of_rotation,
            self.delta,
            self.init_points,
            self.n_iter,
            self.debug_plots_folder,
        )

        maximum = bo.optimize()

        logging.info(f"Optimal parameters: {maximum}")
        logging.info(f"Target: {maximum['target']}")

        if maximum["target"] > -50:
            # Consider a value of -50 as a threshold for the quality of the fit
            logging.info("Using fitted center of rotation...")
            x_center, y_center = maximum["params"].values()
            self.center_of_rotation = (x_center, y_center)

            #  write optimal center in a text file
            with open(
                self.debug_plots_folder / "optimal_center_of_rotation.txt", "w"
            ) as f:
                f.write(f"Optimal center of rotation: {x_center}, {y_center}")

    def plot_max_projection_with_center(
        self, stack, name="max_projection_with_center"
    ):
        """Plots the maximum projection of the image stack with the center
        of rotation.
        This plot will be saved in the ``debug_plots`` folder.
        Please inspect it to check that the center of rotation is correctly
        placed.
        """
        logging.info("Plotting max projection with center...")

        max_projection = np.max(stack, axis=0)

        fig, ax = plt.subplots(1, 1, figsize=(5, 5))

        ax.imshow(max_projection, cmap="gray")
        ax.scatter(
            self.center_of_rotation[0],
            self.center_of_rotation[1],
            color="red",
            marker="x",
        )

        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

        ax.axis("off")

        plt.savefig(str(self.debug_plots_folder / name) + ".png")
        plt.close()

    def derotate_frames_line_by_line(self) -> np.ndarray:
        """Wrapper for the function ``derotate_an_image_array_line_by_line``.
        Before calling the function, it finds the F0 image offset with
        ``find_image_offset``.

        Returns
        -------
        np.ndarray
            The rotated image stack.
        """
        logging.info("Starting derotation by line...")

        if self.debugging_plots:
            self.plot_max_projection_with_center(self.image_stack)

        #  By default rotation_plane_angle and rotation_plane_orientation are 0
        #  they have to be overwritten before calling the function.
        #  To calculate them please use the ellipse fit.
        derotated_image_stack = derotate_an_image_array_line_by_line(
            self.image_stack,
            self.rot_deg_line,
            blank_pixels_value=self.offset,
            center=self.center_of_rotation,
            plotting_hook_line_addition=(self.hooks or {}).get(
                "plotting_hook_line_addition"
            ),
            plotting_hook_image_completed=(self.hooks or {}).get(
                "plotting_hook_image_completed"
            ),
            use_homography=self.rotation_plane_angle != 0,
            rotation_plane_angle=self.rotation_plane_angle,
            rotation_plane_orientation=self.rotation_plane_orientation,
        )

        if self.debugging_plots:
            self.plot_max_projection_with_center(
                derotated_image_stack,
                name="derotated_max_projection_with_center",
            )

        logging.info("✨ Image stack derotated ✨")
        return derotated_image_stack

    @staticmethod
    def add_circle_mask(
        image_stack: np.ndarray,
        diameter: int = 256,
    ) -> np.ndarray:
        """Adds a circular mask to the rotated image stack. It is useful
        to hide the portions of the image that are not sampled equally
        during the rotation.
        If a diameter is specified, the image stack is cropped to match
        the diameter. The mask is then added to the cropped image stack,
        and the cropped image stack is padded to match the original size.
        This is important when the images are registered to correct from
        motion artifacts.

        Parameters
        ----------
        image_stack : np.ndarray
            The image stack that you want to mask.
        diameter : int, optional
            The diameter of the circular mask, by default 256

        Returns
        -------
        np.ndarray
            The masked image stack.
        """
        img_height, img_width = image_stack.shape[1:3]

        #  crop the image to a centred diameter x diameter square
        top = (img_height - diameter) // 2
        left = (img_width - diameter) // 2
        image_stack = image_stack[
            :, top : top + diameter, left : left + diameter
        ]

        xx, yy = np.mgrid[:diameter, :diameter]

        circle = (xx - diameter / 2) ** 2 + (yy - diameter / 2) ** 2
        mask = circle < (diameter / 2) ** 2

        img_min = np.nanmin(image_stack)

        masked_img_array = []
        for img in image_stack:
            masked_img_array.append(np.where(mask, img, img_min))

        # pad the image to match the original size
        masked_img_array = np.pad(
            masked_img_array,
            (
                (0, 0),
                (top, img_height - diameter - top),
                (left, img_width - diameter - left),
            ),
            "constant",
            constant_values=img_min,
        )

        return np.array(masked_img_array)

    def save(self, masked: np.ndarray):
        """Saves the masked image stack in the saving folder specified in the
        config file.

        Parameters
        ----------
        masked : np.ndarray
            The masked derotated image stack.
        """
        imwrite(
            str(self.file_saving_path_with_name) + ".tif",
            np.array(masked),
        )
        logging.info(f"Saving {str(self.file_saving_path_with_name) + '.tif'}")
