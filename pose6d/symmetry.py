"""Discrete object symmetries: equivalent poses are T @ S_k."""
import numpy as np

from . import se3


def _differs(D, tol_mm, tol_deg):
    return np.linalg.norm(D[:3, 3]) > tol_mm or np.degrees(np.linalg.norm(se3.log_so3(D[:3, :3]))) > tol_deg


def load_symmetries(models_info, obj_id, max_size=200):
    """BOP symmetries_discrete of one object as (S, 4, 4), identity first, closed under composition.

    Stored symmetries are fitted and inexact: elements closer than 5 deg and 2 % of the diameter are one element.
    """
    info = models_info.get(obj_id, models_info.get(str(obj_id), {}))
    tol_mm = 0.02 * info["diameter"] if "diameter" in info else 1e-3
    given = [np.array(s, float).reshape(4, 4) for s in info.get("symmetries_discrete", [])]
    given = [se3.make(se3.project_rotation(S[:3, :3]), S[:3, 3]) for S in given]
    group = [np.eye(4)]
    for A in group:  # grows while it is walked
        for S in given:
            B = A @ S
            if all(_differs(se3.inverse(C) @ B, tol_mm, 5.0) for C in group):
                group.append(B)
        if len(group) > max_size:
            raise ValueError(f"symmetry set of object {obj_id} does not close")
    return np.stack(group)


def min_error(T_gt, T_est, syms=None, length=50.0):
    """e = log((T_gt S_k)^-1 T_est) with the smallest |rho|^2 + (length |phi|)^2, and k. length in mm per rad."""
    if syms is None:
        return se3.log(se3.inverse(T_gt) @ T_est), 0
    e = se3.log(se3.inverse(T_gt @ syms) @ T_est)
    k = int(np.argmin((e[:, :3] ** 2).sum(1) + length ** 2 * (e[:, 3:] ** 2).sum(1)))
    return e[k], k


def relabel(T, cov, S):
    """The same pose and uncertainty expressed with the equivalent labelling T @ S."""
    A = se3.adjoint(se3.inverse(S))
    return T @ S, A @ cov @ A.T
