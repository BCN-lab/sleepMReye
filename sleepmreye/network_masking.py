"""Yeo 7-network labels and the voxel selection shared by the network analyses (R2.6, Figure S1)."""

import logging

import nibabel as nib
import numpy as np
from nilearn import datasets, image

logger = logging.getLogger(__name__)

NETWORK_NAMES = [
    "Visual",
    "Somatomotor",
    "Dorsal Attention",
    "Ventral Attention",
    "Limbic",
    "Frontoparietal",
    "Default",
]


def network_labels(reference_img: nib.Nifti1Image) -> np.ndarray:
    """
    Yeo 7-network (thick) labels on the grid of a reference image, as in notebook 2b.

    Parameters
    ----------
    reference_img : nib.Nifti1Image
        3D image whose grid the labels are resampled to.

    Returns
    -------
    np.ndarray
        Integer labels, 1 to 7 in the order of `NETWORK_NAMES`, 0 outside the networks.
    """
    yeo = datasets.fetch_atlas_yeo_2011(n_networks=7, thickness="thick")
    resampled = image.resample_to_img(
        yeo.maps,
        reference_img,
        interpolation="nearest",
        force_resample=True,
        copy_header=True,
    )
    labels = resampled.get_fdata()
    if labels.ndim == 4:
        labels = labels[..., 0]
    return labels.astype(int)


def analysis_mask(copes: np.ndarray, flame_mask: nib.Nifti1Image) -> np.ndarray:
    """
    Voxels inside the FLAME mask whose betas vary across participants.

    Parameters
    ----------
    copes : np.ndarray
        4D group FLAME input, participants on the last axis.
    flame_mask : nib.Nifti1Image
        Mask of the FLAME result of the same contrast.

    Returns
    -------
    np.ndarray
        3D boolean mask on the grid of the group maps.
    """
    brain_mask = flame_mask.get_fdata() > 0
    varying_mask = copes.std(axis=-1) > 0
    return brain_mask & varying_mask
