"""SE(3) with tangent order (rho, phi) and right perturbation T = T_hat @ exp(xi). All functions take leading batch axes."""
import numpy as np

_SMALL = 1e-2


def hat(v):
    v = np.asarray(v, float)
    K = np.zeros(v.shape[:-1] + (3, 3))
    K[..., 0, 1] = -v[..., 2]
    K[..., 0, 2] = v[..., 1]
    K[..., 1, 0] = v[..., 2]
    K[..., 1, 2] = -v[..., 0]
    K[..., 2, 0] = -v[..., 1]
    K[..., 2, 1] = v[..., 0]
    return K


def _abc(theta):
    # sin(t)/t, (1 - cos t)/t^2, (t - sin t)/t^3
    t2 = theta * theta
    small = theta < _SMALL
    t = np.where(small, 1.0, theta)
    a = np.where(small, 1 - t2 / 6 + t2 * t2 / 120, np.sin(t) / t)
    b = np.where(small, 0.5 - t2 / 24 + t2 * t2 / 720, 2 * np.sin(t / 2) ** 2 / (t * t))
    c = np.where(small, 1 / 6 - t2 / 120 + t2 * t2 / 5040, (t - np.sin(t)) / (t * t * t))
    return a, b, c


def exp_so3(phi):
    phi = np.asarray(phi, float)
    a, b, _ = _abc(np.linalg.norm(phi, axis=-1))
    K = hat(phi)
    return np.eye(3) + a[..., None, None] * K + b[..., None, None] * (K @ K)


def log_so3(R):
    R = np.asarray(R, float)
    v = 0.5 * np.stack([R[..., 2, 1] - R[..., 1, 2], R[..., 0, 2] - R[..., 2, 0], R[..., 1, 0] - R[..., 0, 1]], -1)
    c = 0.5 * (R[..., 0, 0] + R[..., 1, 1] + R[..., 2, 2] - 1)
    s = np.sqrt((v * v).sum(-1))
    small = s < 1e-4
    phi = v * np.where(small, 1 + s * s / 6, np.arctan2(s, c) / np.where(small, 1.0, s))[..., None]
    far = c < -0.5
    if far.any():
        phi[far] = _log_so3_far(R[far])
    return phi


def _log_so3_far(R):
    m = lambda i, j: R[..., i, j]
    tr = m(0, 0) + m(1, 1) + m(2, 2)
    # Shepperd: the four unnormalised quaternions (w, x, y, z), take the best conditioned
    cand = np.stack([
        np.stack([1 + tr, m(2, 1) - m(1, 2), m(0, 2) - m(2, 0), m(1, 0) - m(0, 1)], -1),
        np.stack([m(2, 1) - m(1, 2), 1 + 2 * m(0, 0) - tr, m(0, 1) + m(1, 0), m(0, 2) + m(2, 0)], -1),
        np.stack([m(0, 2) - m(2, 0), m(0, 1) + m(1, 0), 1 + 2 * m(1, 1) - tr, m(1, 2) + m(2, 1)], -1),
        np.stack([m(1, 0) - m(0, 1), m(0, 2) + m(2, 0), m(1, 2) + m(2, 1), 1 + 2 * m(2, 2) - tr], -1),
    ], -2)
    pick = np.argmax(np.stack([tr, m(0, 0), m(1, 1), m(2, 2)], -1), -1)
    q = np.take_along_axis(cand, pick[..., None, None], -2)[..., 0, :]
    q = q / np.linalg.norm(q, axis=-1, keepdims=True)
    q = np.where(q[..., :1] < 0, -q, q)
    w, v = q[..., 0], q[..., 1:]
    n = np.linalg.norm(v, axis=-1)
    small = n < 1e-7
    k = np.where(small, 2.0, 2 * np.arctan2(n, w) / np.where(small, 1.0, n))
    return v * k[..., None]


def left_jacobian(phi):
    """V of SO(3): exp(xi) has translation V(phi) @ rho."""
    phi = np.asarray(phi, float)
    _, b, c = _abc(np.linalg.norm(phi, axis=-1))
    K = hat(phi)
    return np.eye(3) + b[..., None, None] * K + c[..., None, None] * (K @ K)


def left_jacobian_inv(phi):
    phi = np.asarray(phi, float)
    theta = np.linalg.norm(phi, axis=-1)
    t2 = theta * theta
    small = theta < _SMALL
    t = np.where(small, 1.0, theta)
    d = np.where(small, 1 / 12 + t2 / 720 + t2 * t2 / 30240, 1 / (t * t) - 1 / (2 * t * np.tan(t / 2)))
    K = hat(phi)
    return np.eye(3) - 0.5 * K + d[..., None, None] * (K @ K)


def exp(xi):
    xi = np.asarray(xi, float)
    rho, phi = xi[..., :3], xi[..., 3:]
    T = np.zeros(xi.shape[:-1] + (4, 4))
    T[..., :3, :3] = exp_so3(phi)
    T[..., :3, 3] = (left_jacobian(phi) @ rho[..., None])[..., 0]
    T[..., 3, 3] = 1.0
    return T


def log(T):
    T = np.asarray(T, float)
    phi = log_so3(T[..., :3, :3])
    rho = (left_jacobian_inv(phi) @ T[..., :3, 3:4])[..., 0]
    return np.concatenate([rho, phi], -1)


def inverse(T):
    T = np.asarray(T, float)
    Rt = np.swapaxes(T[..., :3, :3], -1, -2)
    out = np.zeros_like(T)
    out[..., :3, :3] = Rt
    out[..., :3, 3] = -(Rt @ T[..., :3, 3:4])[..., 0]
    out[..., 3, 3] = 1.0
    return out


def adjoint(T):
    """T @ exp(xi) @ T^-1 = exp(adjoint(T) @ xi)."""
    T = np.asarray(T, float)
    R = T[..., :3, :3]
    A = np.zeros(T.shape[:-2] + (6, 6))
    A[..., :3, :3] = R
    A[..., 3:, 3:] = R
    A[..., :3, 3:] = hat(T[..., :3, 3]) @ R
    return A


def project_rotation(R):
    """Nearest rotation in the Frobenius norm."""
    U, _, Vt = np.linalg.svd(np.asarray(R, float))
    D = np.ones(U.shape[:-1])
    D[..., 2] = np.linalg.det(U @ Vt)
    return (U * D[..., None, :]) @ Vt


def make(R, t):
    R = np.asarray(R, float)
    T = np.zeros(R.shape[:-2] + (4, 4))
    T[..., :3, :3] = R
    T[..., :3, 3] = t
    T[..., 3, 3] = 1.0
    return T
