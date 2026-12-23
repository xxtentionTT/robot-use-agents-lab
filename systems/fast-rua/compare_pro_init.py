"""Are the 8 LIBERO-PRO cells' initial states the same for Fast-RUA as for ORA / uni-robot-agent / OpenRUA?

Fast-RUA's harness uses RLinf's LIBERO-PRO fork (d1e11fb); the other systems used the LIBERO-PRO data ORA
downloaded (~/.local/share/ora/.../LIBERO-Pro-data). Both keep the same file names; this compares the
initial-state arrays (state 0 and the others) cell by cell, and the BDDL (:language ...) of each.
Run with the bench-libero Python, after sourcing the LIBERO-PRO env file (it sets LIBERO_CONFIG_PATH):
  source ~/agent_ws/stage5/fastrua/Fast-RUA/harness/.bench-data/libero-pro/env.sh
  ~/agent_ws/stage5/fastrua/Fast-RUA/harness/.venvs/bench-libero/bin/python compare_pro_init.py
Reads files only.
"""
import glob
import os
import re
import sys

import numpy as np
import torch

CELLS = [("libero_object_swap", 7), ("libero_object_task", 4), ("libero_spatial_swap", 0), ("libero_spatial_task", 0),
         ("libero_goal_swap", 7), ("libero_goal_task", 7), ("libero_10_swap", 0), ("libero_10_task", 0)]
LANG = re.compile(r"\(:language\s+([^)]+)\)")


def load(path):
    try:
        x = torch.load(path, weights_only=False)
    except TypeError:
        x = torch.load(path)
    return np.asarray(x)


def main():
    from liberopro.liberopro import get_libero_path
    from liberopro.liberopro.benchmark.libero_suite_task_map import libero_task_map
    ours_bddl = get_libero_path("bddl_files")
    ours_init = None
    for key in ("init_states", "init_files"):  # the fork's config calls it init_states
        try:
            ours_init = get_libero_path(key)
            break
        except AssertionError:
            continue
    if ours_init is None:
        sys.exit("no init_states / init_files entry in the LIBERO-PRO config")
    hits = glob.glob(os.path.expanduser("~/.local/share/ora/**/LIBERO-Pro-data"), recursive=True)
    if not hits:
        sys.exit("ORA's LIBERO-Pro-data not found under ~/.local/share/ora")
    theirs = hits[0]
    print(f"Fast-RUA (RLinf fork): {ours_init}\nORA data:              {theirs}\n")
    for suite, i in CELLS:
        name = libero_task_map[suite][i]
        a = glob.glob(f"{ours_init}/{suite}/{name}.*init")
        b = glob.glob(f"{theirs}/init_files/{suite}/{name}.*init")
        la = LANG.search(open(f"{ours_bddl}/{suite}/{name}.bddl").read())
        bb = f"{theirs}/bddl_files/{suite}/{name}.bddl"
        lb = LANG.search(open(bb).read()) if os.path.isfile(bb) else None
        line = f"{suite}_t{i}: "
        if not a or not b:
            print(line + f"missing file (fast-rua {bool(a)}, ora {bool(b)})"); continue
        x, y = load(a[0]), load(b[0])
        if x.shape != y.shape:
            d0 = float(np.abs(x[0] - y[0]).max()) if x.shape[1:] == y.shape[1:] else float("nan")
            print(line + f"shapes differ {x.shape} vs {y.shape}; state 0 max |diff| {d0:.2e}")
        else:
            print(line + f"{x.shape[0]} states; state 0 max |diff| {np.abs(x[0]-y[0]).max():.2e}; all {np.abs(x-y).max():.2e}")
        same = (la and lb and la.group(1).strip() == lb.group(1).strip())
        print(f"    instruction: {la.group(1).strip() if la else '?'}{'' if same else '   | ORA: ' + (lb.group(1).strip() if lb else '?')}")


if __name__ == "__main__":
    main()
