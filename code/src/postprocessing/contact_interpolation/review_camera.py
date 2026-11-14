"""Camera of the review video's point panels, one per session (Decision K).

The review renderer (``review_video.py``) projects the forearm and the contacts
orthographically with a :class:`ReviewCamera`: a proper rotation whose rows are
the image *right* axis, the *viewing* direction (into the screen, away from the
viewer) and the image *up* axis. The renderer only applies it and fits the
whole forearm into the panel; how the camera was obtained is decided here.

Two sources, chosen by the required YAML option ``camera``:

* ``auto_pca`` (:func:`auto_pca_camera`) - from the session's reference
  forearm, because the forearm sits differently in each session's
  ``rf_centered`` space and one fixed angle does not suit every session:

  - PCA of the forearm vertices (covariance about their centroid);
  - the viewing direction is the least-variance axis, the normal of the
    roughly flat skin patch, so the camera looks straight down onto the skin;
  - the largest-variance (long) axis is the image horizontal; the image up is
    then the second axis, with the sign that keeps the rotation proper (no
    mirror image);
  - sign of the normal: the camera sits on the side of the surface where the
    contacts are, i.e. on the side of ``mean((contact - centroid) . normal)``.
    The forearm PLYs carry no vertex normals (only x, y, z, red, green,
    blue), so the contacts decide. The scanned skin patch is convex towards
    the Kinect and the toucher, and contacts land on its crown, which lies on
    the outer side of the vertex centroid;
  - sign of the long axis: the contact centroid lies on the right half of the
    image, i.e. ``(mean(contact) - centroid) . long > 0``. One rule that needs
    nothing but the camera's own inputs and keeps a session's orientation
    fixed for all its blocks; the RGB layout cannot be used, since the
    ``rf_centered`` space carries no Kinect-camera pose;
  - an exact tie in either sign, or coincident eigenvalues (axes not
    defined), raises instead of picking a side.

* per-session override - ``overrides: {<session_id>: {elev_deg, azim_deg}}``
  gives that session the elevation/azimuth camera the renderer used before
  Decision K (:func:`camera_from_elev_azim`).

All arithmetic is element-wise (no ``@`` / ``dot``): this conda env's BLAS
matmul crashes (see ``review_video.py``).

It knows nothing about files, block CSVs, the DAG or the renderer's layout;
the caller passes the forearm vertices and the contact points.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping, Optional, Tuple

import numpy as np

CAMERA_MODES = ("auto_pca",)
CAMERA_KEYS = ("mode", "overrides")
OVERRIDE_KEYS = ("elev_deg", "azim_deg")
# Relative tolerance of the orthonormality check of a camera rotation.
ROTATION_TOLERANCE = 1e-9


@dataclass(frozen=True)
class ReviewCamera:
    """A proper 3x3 rotation: rows = image right, viewing direction, image up.

    A world point ``p`` relative to the view centre projects to screen
    ``u = right . p`` (to the right), ``v = up . p`` (upwards) and depth
    ``forward . p`` (larger = further from the viewer).
    """

    rotation: np.ndarray = field(repr=False)

    def __post_init__(self):
        rotation = np.array(self.rotation, dtype=np.float64)
        if rotation.shape != (3, 3) or not np.isfinite(rotation).all():
            raise ValueError(f"a camera rotation must be a finite 3x3 array, got {rotation!r}")
        gram = np.array([[float((rotation[i] * rotation[j]).sum()) for j in range(3)]
                         for i in range(3)])
        if np.abs(gram - np.eye(3)).max() > ROTATION_TOLERANCE:
            raise ValueError(f"camera rotation rows are not orthonormal:\n{rotation}")
        if float((_cross(rotation[0], rotation[1]) * rotation[2]).sum()) < 0:
            raise ValueError(f"camera rotation is a reflection (det -1), which mirrors the "
                             f"image:\n{rotation}")
        rotation.setflags(write=False)
        object.__setattr__(self, "rotation", rotation)

    @property
    def right(self) -> np.ndarray:
        return self.rotation[0]

    @property
    def forward(self) -> np.ndarray:
        return self.rotation[1]

    @property
    def up(self) -> np.ndarray:
        return self.rotation[2]


def _cross(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.array([a[1] * b[2] - a[2] * b[1],
                     a[2] * b[0] - a[0] * b[2],
                     a[0] * b[1] - a[1] * b[0]])


def camera_from_elev_azim(elev_deg: float, azim_deg: float) -> ReviewCamera:
    """The elevation/azimuth camera of the renderer before Decision K.

    ``Rx(elev) Rz(azim)``, built analytically: azimuth turns the scene about
    world z, elevation tilts the view down onto it; ``(0, 0)`` looks along +y
    with +x to the right and +z up.
    """
    for name, value in (("elev_deg", elev_deg), ("azim_deg", azim_deg)):
        if not np.isfinite(float(value)):
            raise ValueError(f"{name} must be finite, got {value!r}")
    e, a = np.radians(float(elev_deg)), np.radians(float(azim_deg))
    ce, se, ca, sa = np.cos(e), np.sin(e), np.cos(a), np.sin(a)
    return ReviewCamera(np.array([
        [ca,      -sa,      0.0],
        [ce * sa,  ce * ca, -se],
        [se * sa,  se * ca,  ce],
    ]))


def _principal_axes(points: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Centroid, eigenvalues (ascending) and unit eigenvectors (columns)."""
    centroid = points.mean(axis=0)
    d = points - centroid
    covariance = np.array([[float((d[:, i] * d[:, j]).mean()) for j in range(3)]
                           for i in range(3)])
    values, vectors = np.linalg.eigh(covariance)
    return centroid, values, vectors


def auto_pca_camera(forearm_vertices: np.ndarray, contact_points: np.ndarray) -> ReviewCamera:
    """Camera looking straight down onto the forearm skin, long axis horizontal.

    Args:
        forearm_vertices: (N, 3) reference forearm vertices, N >= 3.
        contact_points: (M, 3) contact points in the same space, M >= 1; they
            decide on which side of the surface the camera sits and which way
            the long axis points (see the module docstring).

    Raises:
        ValueError: on non-finite or too few points, coincident principal
            variances (the axes are not defined), or a contact centroid that
            lies exactly on the fitted plane or exactly on the plane
            through the centroid orthogonal to the long axis (no side).
    """
    vertices = np.asarray(forearm_vertices, dtype=np.float64)
    contacts = np.asarray(contact_points, dtype=np.float64)
    for name, array, minimum in (("forearm vertices", vertices, 3),
                                 ("contact points", contacts, 1)):
        if array.ndim != 2 or array.shape[1] != 3 or len(array) < minimum:
            raise ValueError(f"{name} must be an (N, 3) array with N >= {minimum}, "
                             f"got shape {array.shape}")
        if not np.isfinite(array).all():
            raise ValueError(f"{name} contain non-finite values")

    centroid, values, vectors = _principal_axes(vertices)
    scale = max(float(values[2]), np.finfo(np.float64).tiny)
    if not (values[1] - values[0] > ROTATION_TOLERANCE * scale
            and values[2] - values[1] > ROTATION_TOLERANCE * scale):
        raise ValueError(f"forearm principal variances {values.tolist()} are not distinct; "
                         "the viewing direction or the long axis is not defined")
    normal, long_axis = vectors[:, 0], vectors[:, 2]

    offset = contacts.mean(axis=0) - centroid
    normal_side = float((offset * normal).sum())
    long_side = float((offset * long_axis).sum())
    if normal_side == 0.0:
        raise ValueError("the contact centroid lies on the forearm's fitted plane; "
                         "the camera side is not defined")
    if long_side == 0.0:
        raise ValueError("the contact centroid lies on the forearm's mid-plane across its "
                         "long axis; the long-axis direction is not defined")
    toward_viewer = normal if normal_side > 0 else -normal  # camera on the contact side
    right = long_axis if long_side > 0 else -long_axis      # contacts on the right half
    forward = -toward_viewer
    up = _cross(right, forward)  # proper rotation: right x forward = up
    return ReviewCamera(np.stack([right, forward, up]))


@dataclass(frozen=True)
class CameraOptions:
    """The validated ``camera`` option of the review YAML."""

    mode: str
    overrides: Mapping[str, Tuple[float, float]]  # session id -> (elev_deg, azim_deg)

    @classmethod
    def from_options(cls, options: Mapping, where: str) -> "CameraOptions":
        """``{mode: auto_pca, overrides: {<session>: {elev_deg, azim_deg}}}``.

        ``mode`` is required; ``overrides`` may be left out (no session is
        overridden). Unknown modes or keys raise.
        """
        if not isinstance(options, Mapping):
            raise TypeError(f"{where} must be a mapping, got {options!r}")
        unknown = set(options) - set(CAMERA_KEYS)
        if unknown:
            raise KeyError(f"{where}: unknown key(s) {sorted(unknown)}; "
                           f"expected {list(CAMERA_KEYS)}")
        if "mode" not in options:
            raise KeyError(f"{where}.mode is required (one of {list(CAMERA_MODES)})")
        mode = options["mode"]
        if mode not in CAMERA_MODES:
            raise ValueError(f"{where}.mode must be one of {list(CAMERA_MODES)}, got {mode!r}")
        raw = options.get("overrides", {})
        if raw is None or not isinstance(raw, Mapping):
            raise TypeError(f"{where}.overrides must be a mapping, got {raw!r}")
        overrides = {}
        for session, entry in raw.items():
            here = f"{where}.overrides[{session!r}]"
            if not isinstance(entry, Mapping):
                raise TypeError(f"{here} must be a mapping, got {entry!r}")
            if set(entry) != set(OVERRIDE_KEYS):
                raise KeyError(f"{here} must hold exactly {list(OVERRIDE_KEYS)}, "
                               f"got {sorted(entry)}")
            angles = []
            for key in OVERRIDE_KEYS:
                value = entry[key]
                if isinstance(value, bool) or not isinstance(value, (int, float)) \
                        or not np.isfinite(value):
                    raise ValueError(f"{here}.{key} must be a finite number, got {value!r}")
                angles.append(float(value))
            overrides[str(session)] = tuple(angles)
        return cls(str(mode), overrides)

    def override_for(self, session: str) -> Optional[Tuple[float, float]]:
        """``(elev_deg, azim_deg)`` if ``session`` is overridden, else ``None``."""
        return self.overrides.get(session)
