"""
3D Photoacoustic Image Reconstruction - Time Reversal
Backends:  gpu (CUDA via CuPy, default if available)  |  cpu (C++/OpenMP via tr_cpp)

Uses the data_filt variable from the dataset .mat file.

Usage (--data is required):
    python3 TRHexArray3D_gpu.py --data <file.mat>                  # auto: GPU if available, else CPU
    python3 TRHexArray3D_gpu.py --data <file.mat> --t0-row 100     # override t0_row from PARAMETERS
    python3 TRHexArray3D_gpu.py --data <file.mat> --backend cpu    # or --backend gpu
    python3 TRHexArray3D_gpu.py --data <file.mat> --no-slicer      # don't open 3D Slicer
    python3 TRHexArray3D_gpu.py --data <file.mat> --coords hex61_1mm.mat   # other array size (default: 2 mm)
"""

import argparse
import glob
import os
import shutil
import subprocess
import sys
import time
import warnings

import numpy as np
import scipy.io as sio
from scipy.signal import hilbert

warnings.filterwarnings('ignore', message='CUDA path could not be detected')

HERE = os.path.dirname(os.path.abspath(__file__))
os.chdir(HERE)                                      # so relative paths (coords file, outputs) work from anywhere
sys.path.insert(0, os.path.join(HERE, 'tr_cpu'))    # where the compiled tr_cpp module lives
SLICER_DIR = os.path.join(HERE, 'slicer')

# =============================================================================
# ARGS
# =============================================================================
parser = argparse.ArgumentParser()
parser.add_argument('--data', required=True, help='dataset.mat file (must contain data_filt)')
parser.add_argument('--backend', choices=['auto', 'gpu', 'cpu'], default='auto')
parser.add_argument('--no-slicer', action='store_true', help="don't open the result in 3D Slicer")
parser.add_argument('--t0-row', type=int, default=None, help='time zero (0-based row); default = t0_row in PARAMETERS')
parser.add_argument('--coords', default='hex61_2mm.mat', help='element coordinates .mat (variable "coords", um); default = 2 mm array')
args = parser.parse_args()

# =============================================================================
# PARAMETERS
# =============================================================================
co  = 1.5    # speed of sound, mm/us (water at room temp)
dt  = 0.016  # time step, microseconds (62.5 MHz sampling rate)
dxo = 0.05   # voxel size x, mm
dyo = 0.05   # voxel size y, mm
dzo = 0.025   # voxel size z, mm

zmin = 0.0   # axial bounds, mm
zmax = 13.0
xmax = 7.0   # lateral bounds, mm
ymax = 7.0

xo = np.arange(-xmax, xmax + dxo, dxo)
yo = np.arange(-ymax, ymax + dyo, dyo)
zo = np.arange(zmin,  zmax + dzo, dzo)
ThetaMax = np.pi / 6

t0_row = 96 # time zero (0-based row of data_filt); override with --t0-row
BLANK_MM = 0.8 # blank the artifact: ~first 0.8 mm

# =============================================================================
# INPUTS
# =============================================================================
data = sio.loadmat(args.data)
data_all = data['data_filt']

# ---- time zero: from PARAMETERS, unless given with --t0-row ----
T0_ROW = args.t0_row if args.t0_row is not None else t0_row

n_blank  = int(np.ceil(BLANK_MM / (co * dt)))
n_keep   = int(np.ceil(zmax / (co * dt))) + 2                # enough samples to cover the whole grid depth

PASignal = data_all[T0_ROW:T0_ROW + n_keep, :].astype(float)
PASignal[:n_blank, :] = 0

coord = sio.loadmat(args.coords)['coords'][:, :2].astype(float)   # PMUT centers, um (x0.001 -> mm)
assert coord.shape == (61, 2), f"expected 61 x 2 coordinates in {args.coords}, got {coord.shape}"

# =============================================================================
# BACKENDS
# =============================================================================
def gpu_available():
    try:
        import cupy as cp # CuPy must be installed
        return cp.cuda.runtime.getDeviceCount() > 0 # asks CUDA driver how many GPUs it sees
    except Exception:
        return False

# Run time reversal reconstruction on GPU
def run_gpu():
    import cupy as cp
    from tr_gpu import tr_gpu
    name = cp.cuda.runtime.getDeviceProperties(0)['name'].decode()
    print(f"[GPU] {name}")
    tr_gpu(PASignal, coord, zo, xo, yo, co, dt, ThetaMax)       # warm-up (kernel compile)
    cp.cuda.Device().synchronize() # Synchronize so time is accurate
    t0 = time.time()
    img = tr_gpu(PASignal, coord, zo, xo, yo, co, dt, ThetaMax)
    cp.cuda.Device().synchronize()
    print(f"[GPU] reconstruction: {(time.time() - t0) * 1000:.1f} ms (incl. host<->device copies)")
    return img

# Run time reversal reconstruction on CPU
def run_cpu():
    import tr_cpp
    print(f"[CPU] OpenMP threads: {tr_cpp.num_threads if tr_cpp.openmp_enabled else 1}")
    t0 = time.time()
    img = tr_cpp.time_reversal_reconstruction(PASignal, coord, zo, xo, yo, co, dt, dxo, dyo, dzo, zmin, xmax, ymax, ThetaMax)
    print(f"[CPU] reconstruction: {time.time() - t0:.2f} s")
    return img


# =============================================================================
# RUN
# =============================================================================
backend = args.backend
if backend == 'auto':
    backend = 'gpu' if gpu_available() else 'cpu'
    print(f"Backend: {backend}")
Img = run_gpu() if backend == 'gpu' else run_cpu()

np.save('img_reconstruction.npy', Img)

# =============================================================================
# QUICK RESULTS: depth + -6 dB resolution (abs of raw image, MATLAB method)
# =============================================================================
def fwhm(profile, axis_mm):
    """Width from the first to the last sample >= 50% of the profile's max (-6 dB)."""
    p = profile / profile.max()
    idx = np.where(p >= 0.5)[0]
    return axis_mm[idx[-1]] - axis_mm[idx[0]]

A = np.abs(Img)
iz, ix, iy = np.unravel_index(np.argmax(A), A.shape)      # Img layout is (z, x, y)
print("\n---------------- RESULT ----------------")
print(f"dataset:   {os.path.splitext(os.path.basename(args.data))[0]}")
print(f"peak at:   z = {zo[iz]:.3f} mm   x = {xo[ix]:.3f} mm   y = {yo[iy]:.3f} mm")
print(f"-6 dB:     axial {fwhm(A[:, ix, iy], zo):.3f} mm   "
      f"lateral Y {fwhm(A[iz, ix, :], yo):.3f} mm   "
      f"lateral X {fwhm(A[iz, :, iy], xo):.3f} mm")
print("----------------------------------------\n")

# =============================================================================
# 3D Slicer
# =============================================================================
Env = np.abs(hilbert(Img, axis=0)).astype(np.float32)        # envelope along depth (z)
np.savez(os.path.join(SLICER_DIR, 'img_slicer_tmp.npz'), volume=Env,
         origin=[xo[0], yo[0], zo[0]], spacing=[dxo, dyo, dzo],
         name=os.path.splitext(os.path.basename(args.data))[0])
os.replace(os.path.join(SLICER_DIR, 'img_slicer_tmp.npz'),
           os.path.join(SLICER_DIR, 'img_slicer.npz'))  # Stop slicer from reading file before written

def find_slicer():
    """Find 3D Slicer on Mac or Windows. Set a SLICER_EXE environment variable to override."""
    env = os.environ.get('SLICER_EXE')
    if env and os.path.exists(env):
        return env
    cands = []
    if sys.platform == 'darwin':
        cands += ['/Applications/Slicer.app/Contents/MacOS/Slicer',
                  os.path.expanduser('~/Applications/Slicer.app/Contents/MacOS/Slicer')]
    elif os.name == 'nt':
        for base in (os.environ.get('LOCALAPPDATA', ''), os.environ.get('ProgramFiles', '')):
            cands += glob.glob(os.path.join(base, 'slicer.org', '*', 'Slicer.exe'))
            cands += glob.glob(os.path.join(base, '*Slicer*', 'Slicer.exe'))
    found = shutil.which('Slicer')
    if found:
        cands.append(found)
    cands = [c for c in cands if c and os.path.exists(c)]
    return max(cands, key=os.path.getmtime) if cands else None   # newest install if several


if not args.no_slicer:
    beat = os.path.join(SLICER_DIR, '.slicer_watching')
    if os.path.exists(beat) and time.time() - os.path.getmtime(beat) < 5:
        print("Slicer is already open - it will reload the new result automatically.")
    else:
        SLICER_EXE = find_slicer()
        if SLICER_EXE is None:
            print("Couldn't find 3D Slicer - install it, or set the SLICER_EXE environment variable.")
        else:
            extra = (dict(creationflags=subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP)
                     if os.name == 'nt' else dict(start_new_session=True))
            subprocess.Popen([SLICER_EXE, '--python-script', os.path.join(SLICER_DIR, 'slicer_watch.py')],
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, **extra)
            print(f"Opening 3D Slicer ({SLICER_EXE})...")