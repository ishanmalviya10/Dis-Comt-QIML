"""Run this first:  python check_setup.py
It checks the path in config.py and that hooks.py can reach your code."""
import os, importlib
from config import PROJECT_PATH
print("Project path :", PROJECT_PATH or "(empty)")
print("Path exists  :", os.path.isdir(PROJECT_PATH) if PROJECT_PATH else False)
for lib in ["numpy", "pandas", "scipy", "sklearn"]:
    try:
        importlib.import_module(lib); print(f"{lib:12s} : ok")
    except ImportError:
        print(f"{lib:12s} : MISSING  ->  pip install {'scikit-learn' if lib == 'sklearn' else lib}")
import hooks
for name in ["load_t3_panel", "fit_t3_weights", "run_t2_qaoa", "run_t1", "simulate_horizon_losses"]:
    print(f"hook {name:24s}:", "not filled yet" if "NotImplementedError" in open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "hooks.py")).read().split(f"def {name}")[1].split("\ndef ")[0] else "filled")
try:
    p = hooks.load_t3_panel(); print("T3 panel shape:", p.shape, "(expected (3852, 11))")
except NotImplementedError:
    pass
