from dataclasses import dataclass, field

import numpy as np


@dataclass
class Estimate:
    """cov is the full single-frame covariance; cov_meas is the same without the depth-scale term (what a Fuser takes)."""
    obj_id: int
    T_co: np.ndarray
    cov: np.ndarray
    ok: bool = True
    reason: str = ""
    score: float = 1.0
    info: dict = field(default_factory=dict)
    cov_meas: np.ndarray = None
    depth_scale_sigma: float = 0.0

    def cov_t_camera(self):
        """(3, 3) mm^2, translation covariance in the camera frame."""
        R = self.T_co[:3, :3]
        return R @ self.cov[:3, :3] @ R.T

    def sigma_rot_deg(self):
        return float(np.degrees(np.sqrt(np.linalg.eigvalsh(self.cov[3:, 3:])[-1])))
