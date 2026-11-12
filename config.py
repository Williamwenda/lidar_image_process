"""
which bag to process and where its results go, plus the parameters of every script, from config.yaml;
every script reads this file.

    load_config(path=None, **overrides) -> SimpleNamespace with one attribute per top key of the YAML file:
        route, bag, end_frame : the selected route (end_frame = None: use all frames)
        outputs_dir           : outputs/<route>/, with odometry_dir (from run_odometry.py) and pairs_dir
                                (from make_pairs.py) in it
        run_odometry, make_pairs, visualize_odometry, visualize_pairs : one SimpleNamespace per script section
    Overrides replace top keys, e.g. load_config(route="utias_dome").
    In the run_odometry section, keys ending in _deg are converted to radians and lose the _deg
    (rot_diff_thresh_deg -> rot_diff_thresh).

Every script takes another YAML file as its first argument (python make_pairs.py my_config.yaml); without one,
config.yaml next to this file is used. The module-level names below are those of that file.
"""
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import yaml

HERE = Path(__file__).resolve().parent
DEFAULT_CONFIG = HERE / "config.yaml"
SECTIONS = ("run_odometry", "make_pairs", "visualize_odometry", "visualize_pairs")


def load_config(path=None, **overrides):
    config_path = Path(path or DEFAULT_CONFIG).resolve()
    with open(config_path) as f:
        params = yaml.safe_load(f)
    params.update(overrides)
    routes = params.pop("routes")
    route = params["route"]
    if route not in routes:
        raise KeyError(f"route '{route}' is not one of the routes in {config_path}: {list(routes)}")
    # a route is a bag path, or {bag, end_frame}
    entry = routes[route]
    entry = dict(entry) if isinstance(entry, dict) else {"bag": entry}
    params.update(entry)
    params.update(overrides)  # the overrides win
    params.setdefault("end_frame", None)

    odometry = params["run_odometry"]
    for key in [k for k in odometry if k.endswith("_deg")]:
        odometry[key[:-4]] = float(np.deg2rad(odometry.pop(key)))
    for section in SECTIONS:
        params[section] = SimpleNamespace(**params[section])

    params["config_file"] = config_path
    params["outputs_dir"] = HERE / "outputs" / route   # results go to outputs/<route>/
    params["odometry_dir"] = params["outputs_dir"] / "odometry"   # from run_odometry.py
    params["pairs_dir"] = params["outputs_dir"] / "pairs"         # from make_pairs.py
    return SimpleNamespace(**params)


# the YAML file given as the first argument of the script, else config.yaml
_args = [a for a in sys.argv[1:2] if a.endswith((".yaml", ".yml"))]
CONFIG_FILE = Path(_args[0]).resolve() if _args else DEFAULT_CONFIG
CFG = load_config(CONFIG_FILE)

######## Derived names (of CONFIG_FILE) ########
BAG = CFG.bag
FOLDER_NAME = CFG.route
END_FRAME = CFG.end_frame        # frames from END_FRAME on are not used for the pairs and the map (None = all)
OUTPUTS_DIR = CFG.outputs_dir
ODOMETRY_DIR = CFG.odometry_dir   # from run_odometry.py
PAIRS_DIR = CFG.pairs_dir         # from make_pairs.py
