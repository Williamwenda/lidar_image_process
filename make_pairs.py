"""
Build image pairs with ground-truth pixel correspondences from the frames saved by
run_odometry.py.

Any two frames can be matched (match_frames / match_frame_ids), e.g. frames seen from very
different positions or headings: the odometry pose chain gives the initial guess. Frames are
identified by their index in the sorted list of saved frames (= row in trajectory.csv).

Which pairs: pairs with different viewpoints, chosen from the odometry positions only:
  1. keyframes: a frame each time the sensor has moved keyframe_spacing since the last keyframe
     (drops repeated frames where the robot is slow or stopped)
  2. candidates: for every keyframe and every distance bin (dist_bins, horizontal distance),
     pairs_per_bin random partners in that bin, so pairs spread evenly along the route and over
     the distances; on the same pass or a revisit alike
  3. cheap overlap filter: share of A's points that B sees with the odometry pose
     (predict_overlap) >= min_overlap, before running ICP
  4. match_frames below; ICP quality decides, the odometry gate is only a loose bound

For a pair (A, B):
  1. Initial guess from the odometry: T_AB = T_s_m(A) @ inv(T_s_m(B))   (p_A = T_AB @ p_B,
     both sensor frames at their scan stamps).
  2. Refine T_AB with point-to-plane ICP between the undistorted clouds (rigid: the motion
     distortion is already removed). The match fails (with a notice) if ICP fits badly (too little
     overlap), moves far from the guess (gross failure; the odometry drifts at revisits), ends at a
     different pose when started from perturbed guesses (icp_restarts: the result depends on the
     start), or too few pixels get a correspondence.
  3. For every valid pixel of A: undistorted point -> B's stamp frame -> re-apply B's motion
     distortion (re_mdist; the column, and so the transform, depends on where the point lands,
     hence a fixed-point iteration) -> project with the Ouster model -> sub-pixel (row, col) in
     B's raw image. Keep the match if it is inside B's FOV, B has a return there with a matching
     range (occlusion check), and the B -> A match comes back within cycle_tol px. The round-trip
     error is saved (cycle_err_AB / _BA), so a stricter tolerance can be chosen when loading: it grows
     with the scale change (a surface seen from farther in B is sampled more coarsely there).

Reads outputs/<FOLDER_NAME>/odometry and writes to <out_dir> = outputs/<FOLDER_NAME>/pairs (config.py).

Saved per pair (<out_dir>/<frame A>_<frame B>.npz, H x W = 128 x 1024):
    signal_A, signal_B, reflec_A, reflec_B : (H, W) uint16 raw images
    range_A, range_B           : (H, W) float32 raw range [m], 0 = no return
    corr_AB                    : (H, W, 2) float32 (row, col) in B for every pixel of A, NaN = no match
    corr_BA                    : (H, W, 2) float32 (row, col) in A for every pixel of B, NaN = no match
    cycle_err_AB, cycle_err_BA : (H, W) float32 A -> B -> A (B -> A -> B) round-trip error [px] of each
                                 correspondence (<= cycle_tol), NaN = no match
    corr_range_AB, corr_range_BA : (H, W) float32 range of the matched point in the other scan [m]
                                 (the GT is less accurate at short range; use it to filter / weight)
    T_AB, T_AB_odom            : (4, 4) refined and odometry-only relative pose
    frame_A, frame_B, stamp_A, stamp_B, icp_fitness, icp_rmse, rotated180
Columns are periodic: col is in [0, W), and col in (W-1, W) lies between the last and first column.
<out_dir>/index.csv lists every pair tried (also the failed ones, with the reason): positions,
distance, rotation, predicted overlap, ICP numbers, correspondences.

Run:  python make_pairs.py      (edit the parameters below)
"""
import csv
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import open3d as o3d
from scipy.spatial.transform import Rotation

import config
from core.motion_distortion import re_mdist
from core.ouster_model import OusterModel

######## Parameters (edit by hand) ########
cfg = SimpleNamespace(
    odometry_dir=config.ODOMETRY_DIR,   # folder set in config.py
    out_dir=config.PAIRS_DIR,

    # which pairs (see the top of this file); frames = indices into the sorted list of saved frames
    first_frame=10,                   # skip the first frames while the odometry velocity settles
    max_pairs=None,                   # stop after this many pairs (None = no limit)
    keyframe_spacing=0.5,             # [m] travelled between keyframes
    dist_bins=(1.0, 3.0, 6.0, 10.0, 15.0),   # [m] edges of the horizontal distance bins between A and B
    pairs_per_bin=1,                  # partners each keyframe picks in every bin
    min_overlap=0.10,                 # skip a candidate if B sees less of A (predict_overlap) before ICP
    overlap_range_tol=0.5,            # [m] range agreement in predict_overlap (loose: the odometry drifts)
    seed=0,                           # random choice of the partners

    # ICP refinement: list of (voxel [m], max correspondence dist [m], iterations), coarse -> fine;
    # the coarse first scale lets ICP converge from an odometry guess that drifted by ~1-2 m (revisits)
    icp_scales=[(1.0, 2.0, 30), (0.5, 1.0, 30), (0.25, 0.5, 30), (0.1, 0.2, 50)],
    icp_min_range=1.5,
    icp_max_range=80.0,
    min_fitness=0.2,                 # fail if the ICP fitness is lower (almost no overlap). Pairs 15-20 m
                                     # apart are fine at ~0.3
    max_trans_diff_to_odom=2.0,      # fail if ICP moved further than this from the odometry guess [m]:
    max_rot_diff_to_odom_deg=10.0,   # ... or rotated more [deg]. Only a bound for gross failures: the odometry
                                     # drifts 0.1-0.7 m / < 1 deg at revisits; icp_restarts is the main guard
    icp_restarts=((0.5, 0.5, 3.0), (-0.5, -0.5, -3.0)),   # ICP again from the odometry guess shifted
                                     # by (dx [m], dy [m], yaw [deg]); () disables
    max_restart_diff=(0.03, 0.2),    # fail if a restart ends further than (m, deg) from the result
    min_matches=2000,                # fail if fewer pixels of A get a correspondence

    # correspondence validity
    corr_min_range=1.0,   # no correspondences for closer points (robot body; ambiguous projection) [m]
    re_mdist_iters=5,     # fixed-point iterations for the column of the re-distorted point
    seam_margin=50,       # points projecting this close to the first / last measurement column are
                          # also iterated from the other end of the scan [columns]
    range_abs_tol=0.10,   # [m]
    range_rel_tol=0.02,   # fraction of range
    cycle_tol=2.0,        # max A -> B -> A error [px] of a saved correspondence, < 0 disables (the error is
                          # saved: 1 px keeps ~half of the 6-15 m pairs' correspondences, so choose when loading)

    # output
    rotate180=True,       # rotate images + correspondences (upside-down mount on the Warthog)
)


# ---------------- loading ----------------
def list_frames(odometry_dir):
    """Saved frame files sorted by stamp; a frame's index in this list is its frame id."""
    return sorted((Path(odometry_dir) / "frames").glob("*.npz"), key=lambda f: int(f.stem))


def load_model(odometry_dir):
    meta = json.loads((Path(odometry_dir) / "meta.json").read_text())
    return OusterModel(meta["ouster_metadata"])


def load_frame(path):
    with np.load(path) as data:
        frame = {key: data[key] for key in data.files}
    frame["valid"] = frame["range"] > 0
    return frame


def load_poses(files):
    """T_s_m (N, 4, 4) and odometry success (N,) of every frame (reads only these two arrays)."""
    T_s_m, success = [], []
    for f in files:
        with np.load(f) as data:
            T_s_m.append(data["T_s_m"])
            success.append(bool(data["success"]))
    return np.stack(T_s_m), np.array(success)


# ---------------- choosing pairs by position ----------------
def select_keyframes(positions, success, cfg):
    """A frame each time the sensor has moved keyframe_spacing [m] since the last keyframe."""
    keyframes, last = [], None
    for k in range(cfg.first_frame, len(positions)):
        if success[k] and (last is None or np.linalg.norm(positions[k] - positions[last]) >= cfg.keyframe_spacing):
            keyframes.append(k)
            last = k
    return np.array(keyframes)


def candidate_pairs(keyframes, positions, cfg):
    """For every keyframe and every distance bin, pairs_per_bin random partners whose horizontal
    distance is in that bin. Returns sorted (frame A, frame B) with A < B, each pair once."""
    rng = np.random.default_rng(cfg.seed)
    xy = positions[keyframes, :2]
    dist = np.linalg.norm(xy[:, None] - xy[None], axis=-1)
    pairs = set()
    for a in range(len(keyframes)):
        for lo, hi in zip(cfg.dist_bins[:-1], cfg.dist_bins[1:]):
            partners = np.nonzero((dist[a] >= lo) & (dist[a] < hi))[0]
            for b in rng.choice(partners, min(cfg.pairs_per_bin, len(partners)), replace=False):
                pairs.add((int(keyframes[min(a, b)]), int(keyframes[max(a, b)])))
    return sorted(pairs)


def predict_overlap(fa, fb, model, cfg, step=(2, 4)):
    """Share of A's points (beyond corr_min_range, every step-th row / column) that B sees with the
    odometry pose: projected into B (B's motion distortion ignored), B has a return there within
    overlap_range_tol. A cheap upper estimate of the share of A that gets a correspondence."""
    H, W = model.H, model.W
    T_BA = fb["T_s_m"] @ np.linalg.inv(fa["T_s_m"])
    rows, cols = slice(None, None, step[0]), slice(None, None, step[1])
    use = fa["valid"][rows, cols] & (fa["range"][rows, cols] > cfg.corr_min_range)
    q = fa["xyz_undist"][rows, cols][use].astype(np.float64) @ T_BA[:3, :3].T + T_BA[:3, 3]
    row, col = model.project(q, model.azimuth_col(q))
    row_int = np.clip(np.rint(row).astype(np.int64), 0, H - 1)
    col_int = np.mod(np.rint(col).astype(np.int64), W)
    measured = fb["range"][row_int, col_int]
    seen = (row > -0.5) & (row < H - 0.5) & (measured > 0) & \
           (np.abs(measured - np.linalg.norm(q, axis=1)) < cfg.overlap_range_tol)
    return float(seen.mean()) if len(seen) else 0.0


# ---------------- ICP ----------------
def to_o3d(xyz, voxel):
    pcd = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(xyz))
    return pcd.voxel_down_sample(voxel) if voxel > 0 else pcd


def icp_points(frame, cfg):
    xyz = frame["xyz_undist"][frame["valid"]].astype(np.float64)
    rng = np.linalg.norm(xyz, axis=1)
    return xyz[(rng > cfg.icp_min_range) & (rng < cfg.icp_max_range)]


def run_icp(src_xyz, tgt_xyz, T_init, scales):
    """Multi-scale point-to-plane ICP. Returns T (src -> tgt), fitness, rmse at the finest scale."""
    T = T_init.copy()
    result = None
    for voxel, max_dist, iters in scales:
        src = to_o3d(src_xyz, voxel)
        tgt = to_o3d(tgt_xyz, voxel)
        tgt.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=3.0 * voxel, max_nn=30))
        loss = o3d.pipelines.registration.TukeyLoss(k=max_dist)
        result = o3d.pipelines.registration.registration_icp(
            src, tgt, max_dist, T,
            o3d.pipelines.registration.TransformationEstimationPointToPlane(loss),
            o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=iters),
        )
        T = np.asarray(result.transformation)
    return T, result.fitness, result.inlier_rmse


# ---------------- correspondences ----------------
def predict_in_dst(q, dst, model, start_cols, num_iters):
    """Where dst's (moving) sensor saw the points q (dst sensor frame at dst's stamp).
    Re-applies dst's motion distortion; which column (and so which transform) applies depends on
    where the point lands, so iterate from start_cols (N,): re_mdist -> project -> column -> ...
    Returns the sub-pixel (row, col), the predicted range, |measured - predicted| range at that
    pixel (inf if outside the FOV, dst has no return there, or the column did not converge, e.g. a
    point in the gap between the end and the start of dst's sweep), and whether it converged."""
    H, W = model.H, model.W
    # a point on a pixel border may flip between two rows, whose measurement columns differ by up
    # to the shift spread (a few ms apart); a jump across the seam (~W columns, a full scan) is not
    # convergence, so the column difference is not taken modulo W
    col_tol = np.ptp(model.shift) + 1
    c = start_cols
    converged = np.ones(len(q), dtype=bool)
    for _ in range(num_iters):
        row, col = model.project(re_mdist(q, c, dst["col_T_sc_s"]), c)
        c_new = model.meas_col(row, col)
        converged = np.abs(c_new - c) <= col_tol
        c = c_new
    p = re_mdist(q, c, dst["col_T_sc_s"])
    row, col = model.project(p, c)
    r_pred = np.linalg.norm(p, axis=1)

    row_int = np.clip(np.rint(row).astype(np.int64), 0, H - 1)
    col_int = np.mod(np.rint(col).astype(np.int64), W)
    has_return = (row > -0.5) & (row < H - 0.5) & dst["valid"][row_int, col_int] & converged
    range_residual = np.where(has_return, np.abs(dst["range"][row_int, col_int] - r_pred), np.inf)
    return row, col, r_pred, range_residual, converged


def compute_correspondences(src, dst, T_dst_src, model, cfg):
    """For every valid pixel of src, the sub-pixel (row, col) in dst's raw image and the range of
    the point in dst. NaN where there is no valid match."""
    H, W = model.H, model.W
    corr = np.full((H, W, 2), np.nan, dtype=np.float32)
    corr_range = np.full((H, W), np.nan, dtype=np.float32)

    use = src["valid"] & (src["range"] > cfg.corr_min_range)
    xyz = src["xyz_undist"][use].astype(np.float64)
    q = xyz @ T_dst_src[:3, :3].T + T_dst_src[:3, 3]  # dst sensor frame at dst's stamp

    # start from the column whose encoder angle points at q: within ~12 columns of the answer
    start = model.azimuth_col(q)
    row, col, r_pred, residual, _ = predict_in_dst(q, dst, model, start, cfg.re_mdist_iters)

    # Near the azimuth seam (first / last measurement columns) a point can be seen at the end or
    # at the start of dst's scan (the two are ~one scan of motion apart), so also iterate from the
    # other end and keep the candidate whose range agrees best with dst's measurement.
    near_first = start < cfg.seam_margin
    seam = near_first | (start >= W - cfg.seam_margin)
    idx = np.nonzero(seam)[0]
    other_end = np.where(near_first[idx], W - 1, 0)
    row2, col2, r_pred2, residual2, _ = predict_in_dst(q[idx], dst, model, other_end, cfg.re_mdist_iters)
    second = residual2 < residual[idx]
    sel = idx[second]
    row[sel], col[sel], r_pred[sel], residual[sel] = \
        row2[second], col2[second], r_pred2[second], residual2[second]

    # occlusion check: the range dst measured at that pixel must agree with the predicted range
    ok = residual < cfg.range_abs_tol + cfg.range_rel_tol * r_pred

    src_rows, src_cols = np.nonzero(use)
    corr[src_rows[ok], src_cols[ok], 0] = row[ok]
    corr[src_rows[ok], src_cols[ok], 1] = col[ok]
    corr_range[src_rows[ok], src_cols[ok]] = r_pred[ok]
    return corr, corr_range


def cycle_error(corr_ab, corr_ba):
    """A -> B -> A round-trip error (H, W) [px] of every A->B match: NaN = no A->B match, inf = no way back."""
    H, W = corr_ab.shape[:2]
    err_map = np.full((H, W), np.nan, dtype=np.float32)
    rows, cols = np.nonzero(np.isfinite(corr_ab[..., 0]))
    row_b = np.clip(np.rint(corr_ab[rows, cols, 0]).astype(np.int64), 0, H - 1)
    col_b = np.mod(np.rint(corr_ab[rows, cols, 1]).astype(np.int64), W)
    back = corr_ba[row_b, col_b]
    d_col = np.abs((back[:, 1] - cols + W / 2) % W - W / 2)
    err = np.hypot(back[:, 0] - rows, d_col)
    err_map[rows, cols] = np.where(np.isfinite(err), err, np.inf)
    return err_map


def cycle_check(corr_ab, corr_ba, max_err):
    """Mask (H, W) of A->B matches whose B->A match comes back within max_err px."""
    return cycle_error(corr_ab, corr_ba) <= max_err  # NaN / inf -> False


def explain_no_match(src, dst, T_dst_src, row, col, model, cfg, names=("A", "B")):
    """Why pixel (row, col) of src has no correspondence in dst: the steps of
    compute_correspondences and cycle_check, recomputed for one pixel.
    Returns (reason, pred): pred = (row, col, range) predicted in dst, or None if the point was not
    projected. Gives "passes every check" for a pixel that does have a correspondence."""
    s, d = names
    H, W = model.H, model.W
    reason, pred = one_way_check(src, dst, T_dst_src, row, col, model, cfg, d)
    if reason is not None:
        return reason, pred

    # the one-way checks passed, so it depends on the cycle check, which (as in match_frames) uses
    # the way back before that one was cycle-checked itself
    r_n, c_n = int(np.clip(np.rint(pred[0]), 0, H - 1)), int(np.rint(pred[1])) % W
    back_reason, back = one_way_check(dst, src, np.linalg.inv(T_dst_src), r_n, c_n, model, cfg, s)
    if back_reason is not None:
        return f"cycle check: {d}'s pixel at the match has no correspondence back in {s} ({back_reason})", pred
    err = np.hypot(back[0] - row, (back[1] - col + W / 2) % W - W / 2)
    if cfg.cycle_tol >= 0 and not err <= cfg.cycle_tol:
        return f"cycle check: {s} -> {d} -> {s} comes back {err:.2f} px away (> cycle_tol = {cfg.cycle_tol} px)", pred
    return "passes every check", pred


def one_way_check(src, dst, T_dst_src, row, col, model, cfg, d="B"):
    """compute_correspondences for one pixel. Returns (reason it fails or None, pred = predicted
    (row, col, range) in dst or None)."""
    H, W = model.H, model.W
    rng = src["range"][row, col]
    if rng <= 0:
        return "no return at this pixel", None
    if rng <= cfg.corr_min_range:
        return f"too close: range {rng:.2f} m <= corr_min_range = {cfg.corr_min_range} m", None

    p = src["xyz_undist"][row, col].astype(np.float64)
    q = (T_dst_src[:3, :3] @ p + T_dst_src[:3, 3])[None]
    start = model.azimuth_col(q)
    cand = predict_in_dst(q, dst, model, start, cfg.re_mdist_iters)
    if start[0] < cfg.seam_margin or start[0] >= W - cfg.seam_margin:
        other_end = np.array([W - 1 if start[0] < cfg.seam_margin else 0])
        cand2 = predict_in_dst(q, dst, model, other_end, cfg.re_mdist_iters)
        if cand2[3][0] < cand[3][0]:
            cand = cand2
    r, c, r_pred, residual, converged = (x[0] for x in cand)
    pred = (r, c, r_pred)

    if not converged:
        return (f"the column did not converge: the point falls in the gap between the end and the "
                f"start of {d}'s sweep (azimuth seam), {d} never measured this direction"), pred
    if not -0.5 < r < H - 0.5:
        return f"outside {d}'s vertical field of view (the predicted row is above or below the image)", pred
    r_n, c_n = int(np.clip(np.rint(r), 0, H - 1)), int(np.rint(c)) % W
    if not dst["valid"][r_n, c_n]:
        return f"{d} has no return at the predicted pixel (e.g. sky, absorbing or mirror-like surface)", pred
    measured = dst["range"][r_n, c_n]
    tol = cfg.range_abs_tol + cfg.range_rel_tol * r_pred
    if residual >= tol:
        if measured < r_pred:
            near = (f"; closer than corr_min_range = {cfg.corr_min_range} m, so most likely the robot's own body"
                    if measured <= cfg.corr_min_range else "")
            return (f"occluded in {d}: {d} measured a closer surface, {measured:.2f} m vs {r_pred:.2f} m "
                    f"predicted (|diff| {residual:.2f} m > {tol:.2f} m){near}"), pred
        return (f"range check failed: {d} measured a farther surface, {measured:.2f} m vs {r_pred:.2f} m "
                f"predicted (|diff| {residual:.2f} m > {tol:.2f} m): depth edge, moving object, "
                f"or a surface {d} did not see"), pred
    return None, pred


# ---------------- output helpers ----------------
def rotate180(img):
    return np.ascontiguousarray(img[::-1, ::-1])


def rotate180_corr(corr, H, W):
    out = rotate180(corr).copy()
    out[..., 0] = H - 1 - out[..., 0]
    out[..., 1] = np.mod(W - 1 - out[..., 1], W)
    return out


def pose_diff(T1, T2):
    """Translation [m] and rotation [deg] of T1 @ inv(T2)."""
    D = T1 @ np.linalg.inv(T2)
    return np.linalg.norm(D[:3, 3]), np.rad2deg(np.linalg.norm(Rotation.from_matrix(D[:3, :3]).as_rotvec()))


# ---------------- matching two frames ----------------
def perturb(T, dx, dy, dyaw_deg):
    """T shifted by (dx, dy) [m] and rotated by dyaw [deg] about z, in its target frame."""
    P = np.eye(4)
    P[:3, :3] = Rotation.from_euler("z", dyaw_deg, degrees=True).as_matrix()
    P[:2, 3] = dx, dy
    return P @ T


def match_frames(fa, fb, model, cfg, info=None):
    """Match two odometry frames (any two, not only consecutive ones).
    Returns (pair, message): pair is None if the match failed, and the message says why.
    The pair is in the frames' own pixel coordinates (save_pair applies the 180 deg rotation).
    info: optional dict, filled with the numbers of the match as far as it got (for index.csv)."""
    info = {} if info is None else info
    if not (fa["success"] and fb["success"]):
        info["result"] = "odometry_failed"
        return None, "odometry failed on one of the frames"

    # (1) odometry guess from the pose chain
    T_AB_odom = fa["T_s_m"] @ np.linalg.inv(fb["T_s_m"])
    distance = np.linalg.norm(T_AB_odom[:3, 3])
    heading = np.rad2deg(np.linalg.norm(Rotation.from_matrix(T_AB_odom[:3, :3]).as_rotvec()))
    apart = f"{distance:.1f} m / {heading:.0f} deg apart"
    info.update(dist_m=distance, rot_deg=heading)

    # (2) ICP refinement on the undistorted clouds
    src, tgt = icp_points(fb, cfg), icp_points(fa, cfg)
    T_AB, fitness, rmse = run_icp(src, tgt, T_AB_odom, cfg.icp_scales)
    d_trans, d_rot = pose_diff(T_AB, T_AB_odom)
    info.update(icp_fitness=fitness, icp_rmse=rmse, icp_odom_m=d_trans, icp_odom_deg=d_rot)
    if fitness < cfg.min_fitness:
        info["result"] = "low_fitness"
        return None, f"FAILED ({apart}): ICP fitness {fitness:.2f} < {cfg.min_fitness} - too little overlap"
    if d_trans > cfg.max_trans_diff_to_odom or d_rot > cfg.max_rot_diff_to_odom_deg:
        info["result"] = "far_from_odometry"
        return None, (f"FAILED ({apart}): ICP moved {d_trans:.2f} m / {d_rot:.1f} deg from the odometry guess "
                      f"- odometry drift too large or ICP converged wrongly")
    # ICP again from perturbed guesses: a reliable result does not depend on where ICP started
    restart = [pose_diff(run_icp(src, tgt, perturb(T_AB_odom, *p), cfg.icp_scales)[0], T_AB) for p in cfg.icp_restarts]
    r_trans, r_rot = np.max(restart, axis=0) if restart else (0.0, 0.0)
    info.update(restart_m=r_trans, restart_deg=r_rot)
    if r_trans > cfg.max_restart_diff[0] or r_rot > cfg.max_restart_diff[1]:
        info["result"] = "restarts_disagree"
        return None, (f"FAILED ({apart}): ICP from perturbed guesses ends {r_trans * 100:.1f} cm / {r_rot:.2f} deg "
                      f"from the result - no clear optimum")

    # (3) correspondences in both directions + round-trip check
    corr_ab, range_ab = compute_correspondences(fa, fb, np.linalg.inv(T_AB), model, cfg)
    corr_ba, range_ba = compute_correspondences(fb, fa, T_AB, model, cfg)
    err_ab, err_ba = cycle_error(corr_ab, corr_ba), cycle_error(corr_ba, corr_ab)
    if cfg.cycle_tol >= 0:
        for corr, rng, err in ((corr_ab, range_ab, err_ab), (corr_ba, range_ba, err_ba)):
            drop = ~(err <= cfg.cycle_tol)
            corr[drop], rng[drop], err[drop] = np.nan, np.nan, np.nan
    num_matches = int(np.isfinite(corr_ab[..., 0]).sum())
    info.update(num_matches=num_matches, match_ratio=num_matches / (model.H * model.W))
    if num_matches < cfg.min_matches:
        info["result"] = "few_matches"
        return None, f"FAILED ({apart}): only {num_matches} correspondences (< {cfg.min_matches})"

    pair = dict(signal_A=fa["signal"], signal_B=fb["signal"], reflec_A=fa["reflec"], reflec_B=fb["reflec"],
                range_A=fa["range"], range_B=fb["range"], corr_AB=corr_ab, corr_BA=corr_ba,
                corr_range_AB=range_ab, corr_range_BA=range_ba, cycle_err_AB=err_ab, cycle_err_BA=err_ba, T_AB=T_AB, T_AB_odom=T_AB_odom,
                stamp_A=fa["stamp_ns"], stamp_B=fb["stamp_ns"], icp_fitness=fitness, icp_rmse=rmse)
    info["result"] = "ok"
    message = (f"ok ({apart}): fitness {fitness:.2f}, ICP - odometry {d_trans * 100:.1f} cm / {d_rot:.2f} deg, "
               f"restarts within {r_trans * 100:.1f} cm / {r_rot:.2f} deg, {num_matches} correspondences ({100 * num_matches / (model.H * model.W):.0f}% of A)")
    return pair, message


def match_frame_ids(frame_a, frame_b, cfg=cfg):
    """Match two frames given by their index (row in trajectory.csv). Returns (pair, message)."""
    files = list_frames(cfg.odometry_dir)
    model = load_model(cfg.odometry_dir)
    pair, message = match_frames(load_frame(files[frame_a]), load_frame(files[frame_b]), model, cfg)
    if pair is not None:
        pair.update(frame_A=frame_a, frame_B=frame_b)
    return pair, message


def save_pair(pair, out_dir, model, cfg):
    """Save a pair as <out_dir>/<frame A>_<frame B>.npz (rotated 180 deg if cfg.rotate180)."""
    out_dir = Path(out_dir)
    name = f"{int(pair['frame_A']):06d}_{int(pair['frame_B']):06d}"
    data = dict(pair)
    if cfg.rotate180:
        for key in ["signal_A", "signal_B", "reflec_A", "reflec_B", "range_A", "range_B",
                    "corr_range_AB", "corr_range_BA", "cycle_err_AB", "cycle_err_BA"]:
            data[key] = rotate180(data[key])
        data["corr_AB"] = rotate180_corr(data["corr_AB"], model.H, model.W)
        data["corr_BA"] = rotate180_corr(data["corr_BA"], model.H, model.W)
    np.savez_compressed(out_dir / f"{name}.npz", **data, rotated180=cfg.rotate180)
    return name


# ---------------- main ----------------
INDEX_COLUMNS = ["frame_A", "frame_B", "x_A", "y_A", "z_A", "x_B", "y_B", "z_B", "overlap_pred", "dist_m", "rot_deg",
                 "icp_fitness", "icp_rmse", "icp_odom_m", "icp_odom_deg", "restart_m", "restart_deg",
                 "num_matches", "match_ratio", "result"]


def print_summary(rows, cfg):
    """Pairs tried and kept per distance bin, and why the others failed."""
    print("\nhorizontal distance   tried   kept")
    dist = np.array([np.hypot(r["x_A"] - r["x_B"], r["y_A"] - r["y_B"]) for r in rows])
    kept = np.array([r["result"] == "ok" for r in rows])
    for lo, hi in zip(cfg.dist_bins[:-1], cfg.dist_bins[1:]):
        b = (dist >= lo) & (dist < hi)
        print(f"  {lo:4.1f} - {hi:4.1f} m      {b.sum():6d} {kept[b].sum():6d}")
    results, counts = np.unique([r["result"] for r in rows], return_counts=True)
    print("results: " + ", ".join(f"{r} {c}" for r, c in zip(results, counts)))


def main(cfg):
    out_dir = Path(cfg.out_dir)
    if any(out_dir.glob("*.npz")):
        raise FileExistsError(f"{out_dir} already has pairs: delete them or change out_dir")
    out_dir.mkdir(parents=True, exist_ok=True)
    model = load_model(cfg.odometry_dir)
    files = list_frames(cfg.odometry_dir)
    T_s_m, success = load_poses(files)
    positions = np.linalg.inv(T_s_m)[:, :3, 3]  # sensor positions in the map frame
    print(f"{len(files)} odometry frames in {cfg.odometry_dir}")

    keyframes = select_keyframes(positions, success, cfg)
    frame_pairs = candidate_pairs(keyframes, positions, cfg)
    print(f"{len(keyframes)} keyframes ({cfg.keyframe_spacing} m apart), {len(frame_pairs)} candidate pairs")

    rows, n_pairs = [], 0
    with open(out_dir / "index.csv", "w", newline="") as fp:
        writer = csv.DictWriter(fp, INDEX_COLUMNS, extrasaction="ignore")
        writer.writeheader()
        for frame_a, frame_b in frame_pairs:
            fa, fb = load_frame(files[frame_a]), load_frame(files[frame_b])
            info = dict(frame_A=frame_a, frame_B=frame_b, overlap_pred=predict_overlap(fa, fb, model, cfg),
                        **dict(zip(["x_A", "y_A", "z_A"], positions[frame_a])),
                        **dict(zip(["x_B", "y_B", "z_B"], positions[frame_b])))
            if info["overlap_pred"] < cfg.min_overlap:
                info["result"] = "low_overlap"
                pair, message = None, f"skipped: predicted overlap {info['overlap_pred']:.2f} < {cfg.min_overlap}"
            else:
                pair, message = match_frames(fa, fb, model, cfg, info)
            print(f"frames {frame_a:5d} -> {frame_b:5d}: {message}")
            writer.writerow({k: (f"{v:.4f}" if isinstance(v, (float, np.floating)) else v) for k, v in info.items()})
            fp.flush()
            rows.append(info)
            if pair is None:
                continue
            pair.update(frame_A=frame_a, frame_B=frame_b)
            save_pair(pair, out_dir, model, cfg)
            n_pairs += 1
            if cfg.max_pairs is not None and n_pairs >= cfg.max_pairs:
                break
    print_summary(rows, cfg)
    print(f"wrote {n_pairs} of {len(rows)} pairs tried to {out_dir} (index.csv: every pair tried)")


if __name__ == "__main__":
    main(cfg)
