"""
Inspect the correspondences of a pair of the training data: an ICP pair (outputs/<route>/pairs, make_pairs.py) or a
synthetic pair (outputs/synth_<bag>/pairs, lidar_image_study/synth_pairs).

Which pair (the visualize_pairs section of config.yaml): pair = <folder in outputs/>/<pair>, <pair> a pair file name
(<frame A>_<frame B>) or its index in the folder (0, 1, ...). By default the pair file is shown as saved: its images
(IMAGE, e.g. signal_fpn, as trained on, with the augmentation of the train pairs) and correspondences; its warp /
augmentation (index.csv, augment.csv) is in the title. An ICP pair file saved with the stored images only (signal,
reflec) gets a processed IMAGE made from the raw scans in the bag (clean, without the augmentation). rematch (ICP routes only): the two frames of the pair are
matched again (make_pairs.match_frames, frames = rows of the route's trajectory.csv), which adds the 3-D distance of
a match, the reason why a pixel has no correspondence, and the 3-D view (plot_3d); a processed IMAGE is then made
from the raw scans in the bag (clean, without the augmentation).

Correspondence inspector (2-D):
  Image A on top, image B below, shown upright (rotated 180 deg as in the saved pairs if
  make_pairs.cfg.rotate180). Pixels without a correspondence are tinted blue.
  IMAGE: "signal" / "reflec" = the stored images (the cloud's raw fields; contrast-stretched for display; ICP pairs
  only), or a processed image, shown as the network gets it (no stretch): "phys" = the physics image of
  lidar_image_study/preprocessing/phys_step_by_step.py (process(scan, uint8=True), its parameters on its top), or a
  training image of synth_pairs such as "signal_fpn" (needs the synth_pairs calibration).
  * Click a pixel in A (or in B): a line is drawn to its sub-pixel match in the other image, and the
    panels below show the local patches around both points (+ = clicked pixel, x = sub-pixel match)
    and the numbers of the match: sub-pixel coordinates, flow, ranges, forward-backward (cycle)
    error, and (rematch) the 3-D distance to the point measured by the other scan at the matched pixel.
  * rematch: for a pixel without a correspondence, the matching is recomputed for that pixel to tell
    why (too close, seam gap, outside the FOV, no return, occluded / range check, cycle check); where
    the point was predicted to land, it is drawn as a red o with a dashed line.
  * Keys: c = clear the lines, s = save the figure to outputs/<folder>/vis/inspect_<A>_<B>.png
    (nothing is saved otherwise).
  * Matches listed in PIXELS_A (and NUM_RANDOM random ones) are drawn at the start and printed.

3-D view (plot_3d, rematch only):
  The two point clouds, z up, with B shifted by B_OFFSET so the two sit side by side. B is either
  aligned to A with T_AB, or left in its own frame (ALIGN_B). Points with a correspondence are dark
  gray, points without one are light gray (Open3D window).

Run:  python visualize_pairs.py [config.yaml]      (parameters: the visualize_pairs section of config.yaml)
"""
import json
import textwrap
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import open3d as o3d
from matplotlib.patches import ConnectionPatch

import config
import make_pairs

######## Parameters: the visualize_pairs section of config.yaml (loaded by config.py) ########
_p = config.CFG.visualize_pairs
PAIR = str(_p.pair)                                  # <folder in outputs/>/<pair file name or index>
IMAGE = _p.image                                     # "phys", "signal_fpn", or the stored "signal" / "reflec" (ICP pairs)
REMATCH = bool(getattr(_p, "rematch", False))        # ICP routes: match the two frames again (make_pairs.cfg)
PLOT_3D = bool(getattr(_p, "plot_3d", False))        # with rematch: the Open3D view (blocks until closed)
NUM_RANDOM = int(getattr(_p, "num_random", 5))       # random matches of A drawn at the start
PIXELS_A = list(getattr(_p, "pixels_a", []) or [])   # [row, col] of A (displayed, upright) drawn at the start

######## Display (fixed) ########
OUTPUTS_ROOT = config.HERE / "outputs"
SYNTH_PAIRS_DIR = (config.HERE.parent / "lidar_image_study" / "synth_pairs").resolve()   # makes "signal_fpn" (rematch)
PHYS_DIR = (config.HERE.parent / "lidar_image_study" / "preprocessing").resolve()   # phys_step_by_step.py: "phys"
PHYS = "phys"                   # IMAGE: the physics image of phys_step_by_step.process (its parameters on its top), 8 bit
TOPICS = ("signal", "reflec")   # the stored images; any other IMAGE is a processed image (phys, or of synth_pairs)
PATCH_ROWS, PATCH_COLS = 8, 24  # patch half-size [px]
FIG_SIZE = (18, 10)
ALIGN_B = True                  # 3-D: B moved into A's frame with T_AB (False: B in its own frame)
B_OFFSET = [0.0, 0.0, 15.0]     # 3-D: display shift of cloud B [m]
MAX_RANGE_3D = 30.0             # 3-D: points up to this range [m]
MATCHED_GRAY, UNMATCHED_GRAY = 0.25, 0.8   # 3-D: gray of the points with / without a correspondence
###########################################


# ---------------- 3-D view ----------------
def plot_3d(fa, fb, pair, name, odometry_dir):
    meta = json.loads((Path(odometry_dir) / "meta.json").read_text())
    T_r_s = np.linalg.inv(np.array(meta["T_s_r"]))  # sensor -> robot frame (z up)

    # both clouds in a robot frame: A in its own, B in A's (ALIGN_B) or in its own; B then shifted
    T_b_to_display = T_r_s @ pair["T_AB"] if ALIGN_B else T_r_s
    pts_a = fa["xyz_undist"].astype(np.float64) @ T_r_s[:3, :3].T + T_r_s[:3, 3]
    pts_b = fb["xyz_undist"].astype(np.float64) @ T_b_to_display[:3, :3].T + T_b_to_display[:3, 3]
    pts_b = pts_b + np.asarray(B_OFFSET)

    matched_a = np.isfinite(pair["corr_AB"][..., 0])
    matched_b = np.isfinite(pair["corr_BA"][..., 0])
    show_a = fa["valid"] & (fa["range"] < MAX_RANGE_3D)
    show_b = fb["valid"] & (fb["range"] < MAX_RANGE_3D)

    points = np.concatenate([pts_a[show_a], pts_b[show_b]])
    matched = np.concatenate([matched_a[show_a], matched_b[show_b]])
    gray = np.where(matched, MATCHED_GRAY, UNMATCHED_GRAY)
    colors = np.repeat(gray[:, None], 3, axis=1)

    pcd = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(points))
    pcd.colors = o3d.utility.Vector3dVector(colors)
    o3d.visualization.draw_geometries([pcd], window_name=f"frames {name}: dark = matched, light = not matched")


# ---------------- correspondence inspector ----------------
def to_gray(img16):
    """uint16 image -> float in [0, 1], contrast-stretched (a topic); a processed image as it is (x / 65535)."""
    if IMAGE not in TOPICS:
        return img16.astype(np.float64) / 65535.0
    img = img16.astype(np.float64)
    lo, hi = np.percentile(img, [1, 99])
    return np.clip((img - lo) / max(hi - lo, 1), 0, 1)


def display_rgb(gray, matched):
    """Gray image with the pixels that have no correspondence tinted blue."""
    rgb = np.repeat(gray[..., None], 3, axis=-1)
    rgb[~matched] = 0.5 * rgb[~matched] + [0.0, 0.1, 0.35]
    return rgb


def wrap_col(d_col, W):
    """Column difference wrapped to [-W/2, W/2) (the azimuth is periodic)."""
    return (d_col + W / 2) % W - W / 2


def build_view(fa, fb, pair):
    """Everything the inspector looks up, per scan, in the displayed (upright) pixel layout, plus
    the raw (unrotated) frame and correspondences for recomputing a rejected match."""
    H, W = pair["corr_AB"].shape[:2]
    rot = make_pairs.cfg.rotate180
    image = (lambda img: make_pairs.rotate180(img)) if rot else (lambda img: img)
    corr = (lambda c: make_pairs.rotate180_corr(c, H, W)) if rot else (lambda c: c)
    T_AB = pair["T_AB"]
    view = {}
    for s, o, frame, T_other_s in (("A", "B", fa, np.linalg.inv(T_AB)), ("B", "A", fb, T_AB)):
        view[s] = dict(
            gray=to_gray(image(pair[f"{IMAGE}_{s}"])),
            range=image(pair[f"range_{s}"]),
            xyz=image(frame["xyz_undist"]),      # undistorted point, sensor frame at the stamp
            corr=corr(pair[f"corr_{s}{o}"]),     # sub-pixel (row, col) of the match in the other scan
            corr_range=image(pair[f"corr_range_{s}{o}"]),
            T_other_s=T_other_s,                 # this scan's stamp frame -> the other's
            frame=frame,                         # raw layout
        )
    return view, H, W


def flip(row, col, H, W):
    """Displayed <-> raw pixel coordinates (the 180 deg rotation is its own inverse)."""
    if not make_pairs.cfg.rotate180:
        return row, col
    return H - 1 - row, (W - 1 - col) % W


def explain(view, model, src, row, col, H, W):
    """Why pixel (row, col) of scan src has no correspondence. Returns (text lines, predicted
    (row, col) in the other scan in display coordinates, or None)."""
    dst = "B" if src == "A" else "A"
    s, d = view[src], view[dst]
    if s["frame"] is None:   # a synthetic pair: no odometry frames to recompute the match with
        return ["", f"NO CORRESPONDENCE in {dst} (the reason is not recomputed; synthetic pairs: no",
                "  return there, the robot body, outside the warped image or a dropout)"], None
    r_raw, c_raw = flip(row, col, H, W)
    reason, pred = make_pairs.explain_no_match(s["frame"], d["frame"], s["T_other_s"], r_raw, c_raw,
                                               model, make_pairs.cfg, names=(src, dst))
    if reason == "passes every check" and not REMATCH:   # a saved pair with no correspondence here
        reason += (" now, but the saved pair has none: removed by the augmentation's dropout of B, or make_pairs "
                   "settings changed since the pair was saved")
    lines = ["", f"NO CORRESPONDENCE in {dst}. Reason:"] + textwrap.wrap(reason, 64, initial_indent="  ",
                                                                         subsequent_indent="  ")
    if pred is None:
        return lines, None
    r_p, c_p = flip(pred[0], pred[1], H, W)
    lines += ["", f"predicted in {dst} (row, col) = ({r_p:.2f}, {c_p:.2f})   (red o)"]
    if -0.5 < r_p < H - 0.5:
        r_n, c_n = int(np.rint(r_p)), int(np.rint(c_p)) % W
        lines.append(f"range in {dst}   predicted {pred[2]:.2f} m,  measured {d['range'][r_n, c_n]:.2f} m at ({r_n}, {c_n})")
    else:
        lines.append(f"range in {dst}   predicted {pred[2]:.2f} m")
    return lines, (r_p, c_p)


def describe_match(view, model, src, row, col, H, W):
    """Numbers of the match of pixel (row, col) of scan src. Returns (match (row, col) or None,
    rejected prediction (row, col) or None, text)."""
    dst = "B" if src == "A" else "A"
    s, d = view[src], view[dst]
    lines = [f"{src} pixel   (row, col) = ({row}, {col})", f"range {src}       {s['range'][row, col]:.2f} m"]
    r_m, c_m = s["corr"][row, col]
    if not np.isfinite(r_m):
        more, pred = explain(view, model, src, row, col, H, W)
        return None, pred, "\n".join(lines + more)

    d_row, d_col = r_m - row, wrap_col(c_m - col, W)
    # nearest pixel of the match in the other scan, and the way back from there (cycle check)
    r_n, c_n = int(np.clip(np.rint(r_m), 0, H - 1)), int(np.rint(c_m)) % W
    r_back, c_back = d["corr"][r_n, c_n]
    cycle = np.hypot(r_back - row, wrap_col(c_back - col, W)) if np.isfinite(r_back) else np.nan
    # 3-D: this point moved into the other scan vs the point the other scan measured at that pixel
    if s["xyz"] is not None:
        T = s["T_other_s"]
        q = T[:3, :3] @ s["xyz"][row, col] + T[:3, 3]
        dist_3d = np.linalg.norm(q - d["xyz"][r_n, c_n]) if d["range"][r_n, c_n] > 0 else np.nan
    else:
        dist_3d = np.nan
    lines += [
        f"match in {dst}   (row, col) = ({r_m:.2f}, {c_m:.2f})",
        f"flow          (d_row, d_col) = ({d_row:+.2f}, {d_col:+.2f}),  |flow| = {np.hypot(d_row, d_col):.2f} px",
        f"range in {dst}   predicted {s['corr_range'][row, col]:.2f} m,  measured {d['range'][r_n, c_n]:.2f} m "
        f"at ({r_n}, {c_n})",
        f"cycle error   {src} -> {dst} -> {src}: {cycle:.2f} px",
    ]
    if s["xyz"] is not None:
        lines += [f"3-D distance  to {dst}'s point at ({r_n}, {c_n}): {100 * dist_3d:.1f} cm",
                  "              (includes up to one pixel of spacing)"]
    return (r_m, c_m), None, "\n".join(lines)


def patch(gray, row, col, H, W):
    """Window of PATCH_ROWS x PATCH_COLS half-size around integer (row, col), wrapping in azimuth
    (NaN above / below the image). Returns the patch and its extent in unwrapped image coordinates."""
    rows = np.arange(row - PATCH_ROWS, row + PATCH_ROWS + 1)
    cols = np.arange(col - PATCH_COLS, col + PATCH_COLS + 1)
    out = np.full((len(rows), len(cols)), np.nan)
    inside = (rows >= 0) & (rows < H)
    out[inside] = gray[rows[inside]][:, cols % W]
    extent = (cols[0] - 0.5, cols[-1] + 0.5, rows[-1] + 0.5, rows[0] - 0.5)
    return out, extent


class Inspector:
    def __init__(self, view, model, H, W, title, out_path):
        self.view, self.model, self.H, self.W, self.out_path = view, model, H, W, out_path
        self.colors = plt.get_cmap("tab10").colors
        self.artists = []
        self.num_drawn = 0

        self.fig = plt.figure(figsize=FIG_SIZE)
        grid = self.fig.add_gridspec(3, 3, height_ratios=[1, 1, 1.1], width_ratios=[1, 1, 1.4])
        self.ax = {"A": self.fig.add_subplot(grid[0, :]), "B": self.fig.add_subplot(grid[1, :])}
        self.ax_patch = {"A": self.fig.add_subplot(grid[2, 0]), "B": self.fig.add_subplot(grid[2, 1])}
        self.ax_text = self.fig.add_subplot(grid[2, 2])
        self.fig.suptitle(title, fontsize=12)
        for s in ("A", "B"):
            matched = np.isfinite(view[s]["corr"][..., 0])
            self.ax[s].imshow(display_rgb(view[s]["gray"], matched), interpolation="nearest", aspect="auto")
            self.ax[s].set_title(f"image {s} ({IMAGE}), {100 * matched.mean():.0f}% matched "
                                 f"(blue = no correspondence) - click a pixel", fontsize=10)
            self.ax[s].set_ylabel("row")
        self.ax["B"].set_xlabel("column")
        for s in ("A", "B"):
            self.ax_patch[s].set_title(f"patch {s}", fontsize=10)
            self.ax_patch[s].set_xticks([])
            self.ax_patch[s].set_yticks([])
        self.ax_text.axis("off")
        self.show_text("Click a pixel in image A or B.\nKeys: c = clear the lines, s = save the figure.")
        self.fig.tight_layout(rect=[0, 0, 1, 0.97])
        self.fig.canvas.mpl_connect("button_press_event", self.on_click)
        self.fig.canvas.mpl_connect("key_press_event", self.on_key)

    def show_text(self, text):
        self.ax_text.clear()
        self.ax_text.axis("off")
        self.ax_text.text(0, 1, text, va="top", ha="left", family="monospace", fontsize=9,
                          transform=self.ax_text.transAxes)

    def inspect(self, src, row, col):
        """Draw the match of pixel (row, col) of scan src and show its patches and numbers."""
        dst = "B" if src == "A" else "A"
        match, pred, text = describe_match(self.view, self.model, src, row, col, self.H, self.W)
        color = self.colors[self.num_drawn % len(self.colors)]
        self.num_drawn += 1
        self.show_text(text)
        print(f"\n{text}")

        self.artists += self.ax[src].plot(col, row, "+", color=color, ms=12, mew=2)
        if match is not None:
            self.draw_link(src, dst, row, col, match, color, "x", "-")
        elif pred is not None and -0.5 < pred[0] < self.H - 0.5:
            self.draw_link(src, dst, row, col, pred, "red", "o", "--")

        # patches: + = the clicked pixel, x = the sub-pixel match, in image coordinates
        self.draw_patch(src, row, col, (row, col), "+", color)
        target, marker, marker_color = (match, "x", color) if match is not None else (pred, "o", "red")
        if target is not None:
            r_t, c_t = target
            r_c, c_c = int(np.clip(np.rint(r_t), 0, self.H - 1)), int(np.rint(c_t))
            self.draw_patch(dst, r_c, c_c, (r_t, c_c + wrap_col(c_t - c_c, self.W)), marker, marker_color,
                            "" if match is not None else " (rejected prediction)")
        else:
            self.ax_patch[dst].clear()
            self.ax_patch[dst].set_title(f"patch {dst}: no match", fontsize=10)
            self.ax_patch[dst].set_xticks([])
            self.ax_patch[dst].set_yticks([])
        self.fig.canvas.draw_idle()

    def draw_link(self, src, dst, row, col, target, color, marker, style):
        """Marker at target in dst and a line from (row, col) in src, as for sparse feature matches;
        no line across the azimuth seam."""
        r_t, c_t = target
        self.artists += self.ax[dst].plot(c_t, r_t, marker, color=color, ms=10, mew=2, mfc="none")
        if abs(c_t - col) < self.W / 2:
            line = ConnectionPatch(xyA=(col, row), coordsA=self.ax[src].transData, xyB=(c_t, r_t),
                                   coordsB=self.ax[dst].transData, color=color, lw=1.2, ls=style)
            self.fig.add_artist(line)
            self.artists.append(line)

    def draw_patch(self, scan, row, col, marker_rc, marker, color, note=""):
        ax = self.ax_patch[scan]
        ax.clear()
        img, extent = patch(self.view[scan]["gray"], row, col, self.H, self.W)
        ax.imshow(img, cmap="gray", vmin=0, vmax=1, extent=extent, interpolation="nearest", aspect="auto")
        ax.plot(marker_rc[1], marker_rc[0], marker, color=color, ms=14, mew=2, mfc="none")
        ax.set_title(f"patch {scan} around ({row}, {col % self.W}){note}", fontsize=10)

    def on_click(self, event):
        if self.fig.canvas.toolbar is not None and self.fig.canvas.toolbar.mode:
            return  # zooming / panning
        for s in ("A", "B"):
            if event.inaxes is self.ax[s] and event.xdata is not None:
                row = int(np.clip(np.rint(event.ydata), 0, self.H - 1))
                col = int(np.rint(event.xdata)) % self.W
                self.inspect(s, row, col)

    def on_key(self, event):
        if event.key == "c":
            for artist in self.artists:
                artist.remove()
            self.artists, self.num_drawn = [], 0
            self.fig.canvas.draw_idle()
        elif event.key == "s":
            self.save()

    def save(self):
        self.out_path.parent.mkdir(parents=True, exist_ok=True)
        self.fig.savefig(self.out_path, dpi=100)
        print(f"inspector figure -> {self.out_path}")


def start_inspector(view, model, H, W, title, out_path):
    inspector = Inspector(view, model, H, W, title, out_path)
    pixels = [(int(r), int(c)) for r, c in PIXELS_A]
    if NUM_RANDOM > 0:
        rows, cols = np.nonzero(np.isfinite(view["A"]["corr"][..., 0]))
        pick = np.random.default_rng(0).choice(len(rows), min(NUM_RANDOM, len(rows)), replace=False)
        pixels += list(zip(rows[pick], cols[pick]))
    for row, col in pixels:
        inspector.inspect("A", row, col)
    return inspector


def processed_images(fa, fb, key, route):
    """The processed image `key` (PHYS, or a synth_pairs image such as signal_fpn) of both frames -> (img_A, img_B)
    uint16 (uint8 x 257) in the raw scan orientation, like the topics of the pair: the raw scans are read from the
    route's bag by their stamps and processed upright (as for training) by phys_step_by_step.process (PHYS) or by
    lidar_image_study/synth_pairs, then turned back to the raw layout."""
    import sys
    sys.path.insert(0, str(SYNTH_PAIRS_DIR))
    import settings as sp_settings   # synth_pairs/settings.py
    from add_images import scans_by_stamp, session_of
    from bag_io import upright
    from processing import image_specs, load_calibration, process
    cfg = sp_settings.load(SYNTH_PAIRS_DIR / "config.yaml")
    session, bag = session_of(cfg, route)
    if key == PHYS:   # the physics image of preprocessing/phys_step_by_step.py: no session calibration needed
        sys.path.insert(0, str(PHYS_DIR))
        import phys_step_by_step as phys
        make = lambda scan: phys.process(dict(R=scan["reflectivity"].astype(np.float32), d=scan["range"],
                                              valid=scan["valid"], N=scan["intensity"]), uint8=True)[0]
        source = f"phys_step_by_step.process (pattern {phys.PATTERN}, DPIR {phys.DPIR})"
    else:
        spec = next((s for s in image_specs(cfg["processing"]) if s[0] == key), None)
        if spec is None:
            raise ValueError(f"image '{key}' is not 'signal', 'reflec', '{PHYS}' or one of processing.images of "
                             f"{SYNTH_PAIRS_DIR / 'config.yaml'}: {[s[0] for s in image_specs(cfg['processing'])]}")
        calibration = sp_settings.calibration_file(cfg, session)
        if not Path(calibration).exists():
            raise FileNotFoundError(f"image '{key}' needs the synth_pairs calibration {calibration} (run "
                                    f"lidar_image_study/synth_pairs/calibrate.py), or use image: {PHYS}")
        pattern, gains = load_calibration(calibration)
        make = lambda scan: process(scan, spec, pattern, gains)
        source = f"synth_pairs processing, calibration of session {session}"
    scans = dict(scans_by_stamp(bag["path"], [fa["stamp_ns"], fb["stamp_ns"]]))
    out = []
    for frame in (fa, fb):
        scan = scans[int(frame["stamp_ns"])]
        if not np.allclose(scan["range"], frame["range"], atol=2e-3):
            raise RuntimeError(f"the bag's scan at stamp {frame['stamp_ns']} is not the frame's scan")
        img = make(upright(scan))                                       # upright, as for training
        out.append(make_pairs.rotate180(img).astype(np.uint16) * 257)   # back to the raw layout of the pair
    print(f"{key}: made from the bag {bag['path']} with {source}")
    return out


def resolve_pair():
    """PAIR -> (folder, pair file): <folder>/<A>_<B>, or <folder>/<index> (default 0) in the sorted pair files."""
    folder, _, which = PAIR.strip("/").partition("/")
    pairs_dir = OUTPUTS_ROOT / folder / "pairs"
    if which == "" or which.isdigit():
        files = sorted(f for f in pairs_dir.glob("*.npz") if not f.name.endswith(".tmp.npz"))
        if not files:
            raise FileNotFoundError(f"visualize_pairs.pair = '{PAIR}': no pairs in {pairs_dir}")
        return folder, files[min(int(which or 0), len(files) - 1)]
    path = pairs_dir / f"{which}.npz"
    if not path.exists() and not REMATCH:   # rematch: any two frames <A>_<B> of the route, saved as a pair or not
        raise FileNotFoundError(f"visualize_pairs.pair = '{PAIR}': no {path} (rematch: true matches any two frames)")
    return folder, path


def pair_info(path):
    """The pair's line of index.csv (and of augment.csv) -> a short text for the title."""
    import csv
    a, b = (int(x) for x in path.stem.split("_"))
    parts = []
    index = path.parent / "index.csv"
    if index.exists():
        for r in csv.DictReader(open(index)):
            if r.get("frame_A") and int(r["frame_A"]) == a and r.get("frame_B") and int(r["frame_B"]) == b:
                if r.get("yaw_deg"):    # synthetic
                    parts.append(f"synthetic, {r['split']}: yaw {float(r['yaw_deg']):.0f} deg, zoom "
                                 f"{float(r['zoom']):.2f} towards {float(r['zoom_azimuth_deg']):.0f} deg, tilt "
                                 f"{float(r['tilt_deg']):+.1f} deg about {float(r['tilt_azimuth_deg']):.0f} deg")
                    aug = [f"{k[4:]} {float(r[k]):.2f}" for k in ("aug_photons", "aug_beam_gain",
                                                                   "aug_calibration_error", "aug_dropout_pixels") if r.get(k)]
                    parts.append("augmentation: " + (", ".join(aug) if aug else "none"))
                else:                   # ICP
                    parts.append(f"ICP: {float(r['dist_m']):.1f} m, {float(r['rot_deg']):.0f} deg apart")
                break
    augment = path.parent / "augment.csv"
    if augment.exists():
        for r in csv.DictReader(open(augment)):
            if r["pair"] == path.stem:
                aug = [f"{k} {float(r[k]):.2f}" for k in ("photons", "beam_gain", "calibration_error", "dropout_pixels")
                       if r.get(k)]
                parts.append("augmentation of B: " + (", ".join(aug) if aug else "none"))
    return "; ".join(parts)


def show_saved(folder, path):
    """The pair file as saved (its images and correspondences)."""
    with np.load(path) as z:
        pair = {k: z[k] for k in z.files}
    images = sorted({k[:-2] for k in pair if k.endswith(("_A", "_B")) and pair[k].ndim == 2 and pair[k].dtype == np.uint16})
    if f"{IMAGE}_A" not in pair:
        if IMAGE in TOPICS or "stamp_A" not in pair:   # a stored topic, or a synthetic pair: nothing to make it from
            raise KeyError(f"{folder}/{path.stem} has no image '{IMAGE}': it has {images}")
        # an ICP pair saved with the topics only: make IMAGE from the route's bag (clean, as with rematch)
        rot = bool(pair.get("rotated180", False))
        raw = make_pairs.rotate180 if rot else (lambda img: img)   # the saved layout <-> the raw scan layout
        frames = [dict(stamp_ns=int(pair[f"stamp_{s}"]), range=raw(pair[f"range_{s}"])) for s in ("A", "B")]
        pair[f"{IMAGE}_A"], pair[f"{IMAGE}_B"] = (raw(img) for img in processed_images(*frames, IMAGE, folder))
    H, W = pair["corr_AB"].shape[:2]
    view = {s: dict(gray=to_gray(pair[f"{IMAGE}_{s}"]), range=pair[f"range_{s}"], xyz=None,
                    corr=pair[f"corr_{s}{o}"], corr_range=pair[f"corr_range_{s}{o}"], T_other_s=None, frame=None)
            for s, o in (("A", "B"), ("B", "A"))}      # a saved pair is in its display layout already (upright)
    model = None
    odometry_dir = OUTPUTS_ROOT / folder / "odometry"
    if "frame_A" in pair and (odometry_dir / "frames").is_dir():
        # an ICP pair: its odometry frames, to tell why a pixel has no correspondence and the 3-D distance of a match
        if bool(pair.get("rotated180", False)) != bool(make_pairs.cfg.rotate180):
            raise ValueError(f"{path}: rotated180 = {bool(pair['rotated180'])}, but make_pairs.rotate180 = "
                             f"{make_pairs.cfg.rotate180} in the config (the displayed <-> raw pixels would not match)")
        files = make_pairs.list_frames(odometry_dir)
        model = make_pairs.load_model(odometry_dir)
        rot = make_pairs.rotate180 if make_pairs.cfg.rotate180 else (lambda img: img)
        T_AB = pair["T_AB"]
        for s, index, T_other_s in (("A", pair["frame_A"], np.linalg.inv(T_AB)), ("B", pair["frame_B"], T_AB)):
            frame = make_pairs.load_frame(files[int(index)])
            if int(frame["stamp_ns"]) != int(pair[f"stamp_{s}"]):
                raise RuntimeError(f"{path}: frame {int(index)} of {odometry_dir} is not the pair's frame {s} "
                                   f"(stamps differ: run_odometry.py was run again after make_pairs.py?)")
            view[s].update(frame=frame, xyz=rot(frame["xyz_undist"]), T_other_s=T_other_s)
    info = pair_info(path)
    print(f"{folder}/{path.stem} ({info}); images in the file: {images}")
    if PLOT_3D:
        print("plot_3d: only with rematch (a saved pair has no undistorted clouds)")
    inspector = start_inspector(view, model, H, W, f"{folder}/{path.stem}: {info}",
                                OUTPUTS_ROOT / folder / "vis" / f"inspect_{path.stem}.png")
    plt.show()
    del inspector


def show_rematched(folder, path):
    """The two frames of an ICP pair matched again (make_pairs.match_frames)."""
    odometry_dir = OUTPUTS_ROOT / folder / "odometry"
    if not (odometry_dir / "frames").is_dir():
        raise ValueError(f"rematch: {folder} has no odometry frames (only the ICP routes have; synthetic pairs: "
                         f"rematch: false)")
    frame_a, frame_b = (int(x) for x in path.stem.split("_"))
    files = make_pairs.list_frames(odometry_dir)
    model = make_pairs.load_model(odometry_dir)
    fa, fb = make_pairs.load_frame(files[frame_a]), make_pairs.load_frame(files[frame_b])
    pair, message = make_pairs.match_frames(fa, fb, model, make_pairs.cfg)
    dt = (fb["stamp_ns"] - fa["stamp_ns"]) * 1e-9
    print(f"{folder}: frames {frame_a} -> {frame_b} ({dt:.1f} s apart): {message}")
    if pair is None:
        return
    if IMAGE not in TOPICS:
        pair[f"{IMAGE}_A"], pair[f"{IMAGE}_B"] = processed_images(fa, fb, IMAGE, folder)
    if PLOT_3D:
        plot_3d(fa, fb, pair, path.stem, odometry_dir)
    view, H, W = build_view(fa, fb, pair)
    inspector = start_inspector(view, model, H, W, f"{folder}: frames {frame_a} (A) and {frame_b} (B), matched "
                                f"again: {message}", OUTPUTS_ROOT / folder / "vis" / f"inspect_{path.stem}.png")
    plt.show()
    del inspector


def main():
    folder, path = resolve_pair()
    if REMATCH:
        show_rematched(folder, path)
    else:
        show_saved(folder, path)


if __name__ == "__main__":
    main()
