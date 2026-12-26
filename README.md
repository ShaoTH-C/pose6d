# pose6d

**How much can a moving camera tell us about the depth of a stationary object?** At 750 mm range, ten simulated views spread over 90° gave a median depth error of 1.63 mm with covariance-weighted consensus. With the camera fixed, the same estimator missed by 15.22 mm. Switching to the still-camera model reduced that error to 2.78 mm.

`pose6d` combines object poses from a short sequence into a world pose, a 6 × 6 covariance and a mask of the observations that agreed. It takes poses from any estimator, resolves object symmetries, estimates a shared depth bias and can restart a track when an object moves.

![Camera geometry](docs/method.svg)

*Figure 1. Why camera motion matters.* The long axis of each position error ellipse follows a viewing ray. The two views constrain nearly the same direction at 24° (a) and complementary directions at 90° (b). The black contour illustrates the inverse sum of precisions for two independent planar observations. This geometric illustration omits the shared scale term.

## Fuse a sequence

From the repository root, use Python 3.10 or newer. The core uses NumPy, SciPy and headless OpenCV.

```sh
python -m pip install .
python examples/fuse_views.py
```

The example injects a 2% common depth bias and two 90° rotation errors. At the last frame the translation error is 41.7 mm for that observation and 0.9 mm for the fused pose. Six of eight frames agree. The recovered bias is +1.8% with a model standard deviation of 0.6 percentage points.

For a short lateral camera motion, use one `Fuser` per physical instance. The following self-contained sequence looks at an object near (0, 0, 750) mm. Each camera retains the world orientation.

```python
import numpy as np
from pose6d import Estimate, Fuser

track = Fuser(window=10, still_camera=True)
cov = np.diag([4.0, 4.0, 15.0, 0.05, 0.05, 0.05]) ** 2
for x, depth in zip([-20, -10, 0, 10, 20], [744, 753, 760, 747, 751]):
    T_wc = np.eye(4)
    T_wc[0, 3] = x
    T_co = np.eye(4)
    T_co[:3, 3] = [-x, 0, depth]
    track.add(Estimate(obj_id=1, T_co=T_co, cov=cov), T_wc)

if track.ok:
    print(track.T_wo[:3, 3].round(2), track.inliers.sum())
    print(np.sqrt(np.diag(track.cov)).round(3))
```

- `T_co` maps object points to the camera. `T_wc` maps camera points to the world. Both are 4 × 4 homogeneous transforms. Translation is in millimetres.
- Covariance describes a right perturbation $T\exp(\xi^\wedge)$ in the local frame. The first three components translate in mm, the last three rotate in radians. Use `cov_wc` in `add` for camera pose covariance.
- If the single-frame `cov` includes a common scale component, supply `cov_meas` without that component to avoid double counting. `Fuser` uses the largest reported scale uncertainty in the window or 0.03 by default. Pass `depth_scale_sigma=0` to disable the state.
- For known symmetries, pass `symmetries=model.symmetries`. Check `inliers` and `moved` after each update. Set `min_inliers` to require more than one observation before accepting a result.

## Joint pose and depth scale

For view $i$, the observed world pose is $Y_i=T_{wc,i}T_{co,i}$. The solver chooses an equivalent orientation or pose $Y_i S_i$ using the object's symmetry group. At the current world pose $X$, the default solver stacks the following six-dimensional residuals.

$$
e_i=\log(X^{-1}Y_i S_i)^\vee,\qquad
h_i=\begin{bmatrix} R_i^\top t_i \\ 0_3 \end{bmatrix},\qquad
r_i=e_i-\delta\xi-h_i\beta
$$

Here $(R_i,t_i)$ is the relabelled camera-frame pose, $\delta\xi$ the local pose increment and $\beta$ the fractional scale error shared across views. With stacked covariance $C$, each iteration solves

$$
\min_{\delta\xi,\beta}\ r^\top C^{-1}r+
\frac{(\beta-\beta_0)^2}{\sigma_\beta^2}, \qquad
X \leftarrow X\exp(\delta\xi^\wedge).
$$

Each observation seeds a candidate consensus set. A six-dimensional chi-square gate at 99% rejects large residuals. A mutually consistent pair of recent frames in conflict with the old track can trigger a restart. Optional inter-view correlation falls exponentially with angular separation and defaults to zero.

With nearly parallel rays, depth and scale are difficult to distinguish. The still-camera variant recomputes rays from the current position and damps the scale update when the data leave it weakly constrained. A stationary camera cannot identify a constant range bias from repeated observations alone.

## Camera sweep

```sh
python benchmarks/spread.py --draws 64 0 5 15 30 60 90 180
```

![Depth error by angle](docs/results.svg)

*Figure 2. Ten views per window, 64 independent simulated windows per span.* Panel (a) shows median absolute translation error along the final viewing ray. Panel (b) divides each still-camera median by the corresponding baseline. Bars are paired 95% bootstrap intervals from 500 resamples. The two series in (b) are displaced horizontally by ±1.15° for legibility. The dashed line marks equal error.

The 448 windows use exact camera poses, 4 mm lateral noise, 2% depth noise and 3° rotation noise. No common bias or gross outliers were injected in this sweep. At 15° the plain translation mean achieved 3.27 mm, ahead of both fusion modes (4.43 and 8.93 mm). At 90° the mean gave 2.92 mm, compared with 1.76 mm in still-camera mode and 1.63 mm with the default. The crossover depends on the noise model.

## Recorded BOP sequences

The table reports prior evaluations of the default moving-camera model on published pose CSVs. Each arrow compares the original single-frame estimate with causal fusion over up to ten observations. These experiments use known camera motion, which gives the fused method additional information. They are separate from the single-image leaderboard.

| Sequence | Input poses | BOP'19 AR ↑ | Median translation (mm) ↓ | Gross errors (%) ↓ |
|---|---|---:|---:|---:|
| LM-O | CDPNv2 | 0.624 → 0.728 | 19.5 → 8.4 | 12.5 → 8.8 |
| LM-O | GDRNPP | 0.686 → 0.768 | 16.5 → 7.4 | 8.4 → 8.0 |
| T-LESS | CDPNv2 | 0.407 → 0.564 | 29.4 → 5.8 | 48.4 → 37.4 |
| T-LESS | GDRNPP | 0.795 → 0.929 | 7.1 → 1.0 | 6.9 → 4.3 |

AR averages recall for VSD, MSSD and MSPD over BOP targets, including misses. The error summaries use returned estimates. A gross error exceeds half the object diameter or 30° after accounting for symmetry.

**LM-O** supplied the 200-frame design sequence with 1,445 targets. Camera motion was reconstructed from ground truth of the other objects. Some objects moved repeatedly. A plain ten-frame mean gave median errors of 51.8 and 27.3 mm respectively. On the frequently moved ape object, CDPNv2 AR fell from 0.614 to 0.597 after fusion.

**T-LESS** supplied 1,000 images from 20 static scenes with 6,423 target instances and camera extrinsics. This evaluation kept the LM-O fusion defaults. On continuously symmetric objects, 54.8% of the fused CDPNv2 estimates remained gross errors. The restart detector also reported 91 false movements for CDPNv2 and 22 for GDRNPP. See the [protocol, input IDs and scoring commands](benchmarks/README.md).

## How much to trust the covariance

The default covariance can be substantially overconfident. On LM-O, only 24% of fused CDPNv2 poses contained the truth in the nominal 90% ellipsoid. Fitting constants on other camera tracks raised coverage to 75%. Excluding gross failures gave 27% and 83%, respectively. T-LESS coverage with the defaults was 49% for CDPNv2 and 90% for GDRNPP. Measure coverage on held-out scenes from the intended application before using the covariance for decisions. `Fuser.from_constants` accepts fitted parameters.

For single-frame estimation, `pose6d.solve` accepts image-to-object correspondences and optional depth points. The optional ResNet-34 front end needs `python -m pip install ".[torch]"`, compatible object models and a trusted checkpoint. In a separate training experiment with two million synthetic samples, calibration on synthetic scene 48 gave 84% coverage of the nominal 90% ellipsoid on scene 49 after excluding gross failures. On LM-O this fell to 11% for RGB and 3% for RGB-D. The dataset table above uses external submissions.

## Tests and license

```sh
python -m pip install ".[dev]"
python -m pytest -q
```

Tests that need models, recordings or a training environment have additional prerequisites. The source is available under the [MIT license](LICENSE).
