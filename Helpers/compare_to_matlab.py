"""
Compare a reconstruction made by the lab's MATLAB code with this Python code,
on exactly the same data, samples, blanking, sensor coordinates and grid.

It reads everything it needs from the MATLAB result file
(Reconstructed/<name>_reconstruction.mat: Img, xo, yo, zo, Data_input_indices,
PASignal_zeroed_indices, coord), reconstructs the same dataset in Python with those
settings, and reports how well the two volumes agree.

Usage (from TR_Recon_Package_V1):
    python compare_to_matlab.py --matlab "../Reconstructed/pmut_#28_bead150_3_reconstruction.mat" ^
                                --data   "../Processed/pmut_#28_bead150_3_PMUT_61_channels_64.mat"

Options:
    --var data_filt|data_raw   which variable the MATLAB run used (default data_filt)
    --backend gpu|cpu          Python backend (default gpu; cpu needs a lot of memory on fine grids)
    --coords FILE              sensor coordinates to use instead of the 'coord' saved in the MATLAB file
    --co 1.5  --dt 0.016       speed of sound (mm/us) and sample interval (us), if the MATLAB run differed
"""
import argparse
import os
import sys

import numpy as np
import scipy.io as sio

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

p = argparse.ArgumentParser()
p.add_argument('--matlab', required=True, help="MATLAB reconstruction .mat (Img, xo, yo, zo, ...)")
p.add_argument('--data', required=True, help="the 61-channel dataset .mat that MATLAB reconstructed")
p.add_argument('--var', default='data_filt')
p.add_argument('--backend', choices=['gpu', 'cpu'], default='gpu')
p.add_argument('--coords', default=None)
p.add_argument('--co', type=float, default=1.5)
p.add_argument('--dt', type=float, default=0.016)
p.add_argument('--theta-deg', type=float, default=30.0)
p.add_argument('--flip', action='store_true', help='invert the signal sign (to match MATLAB code that uses -diff)')
args = p.parse_args()

def load_mat(path):
    """Load a .mat file; handles both the classic format and MATLAB -v7.3 (HDF5) files."""
    try:
        return sio.loadmat(path, squeeze_me=True)
    except (NotImplementedError, ValueError):        # -v7.3 (HDF5) file
        import h5py
        out = {}
        with h5py.File(path, 'r') as f:
            for k in f.keys():
                if k.startswith('#'):
                    continue
                v = f[k][()]
                if isinstance(v, np.ndarray) and v.ndim >= 2:
                    v = v.T                          # HDF5 stores MATLAB arrays transposed
                out[k] = np.squeeze(v)
        return out


# ---------------------------------------------------------------- MATLAB result
M = load_mat(args.matlab)
Img_m = np.asarray(M['Img'], dtype=np.float32)                      # (z, x, y)
xo, yo, zo = (np.asarray(M[k], dtype=np.float64).ravel() for k in ('xo', 'yo', 'zo'))
rows = np.atleast_1d(M['Data_input_indices']).astype(int)          # MATLAB 1-based rows
zeroed = np.atleast_1d(M['PASignal_zeroed_indices']).astype(int)
t0 = rows[0] - 1                                                   # -> Python 0-based start row
n_keep = rows[-1] - rows[0] + 1
n_blank = int(zeroed.max()) if zeroed.size else 0

if args.coords:
    coord = np.loadtxt(args.coords)
    coord_src = args.coords
elif 'coord' in M:
    coord = np.asarray(M['coord'], dtype=np.float64)
    coord_src = "coord saved in the MATLAB file"
else:
    sys.exit("No 'coord' in the MATLAB file - pass --coords <file>")

print(f"MATLAB file : {os.path.basename(args.matlab)}")
print(f"Grid        : {len(zo)} x {len(xo)} x {len(yo)}  "
      f"(x {xo[0]:.3f}..{xo[-1]:.3f}, y {yo[0]:.3f}..{yo[-1]:.3f}, z {zo[0]:.3f}..{zo[-1]:.3f} mm)")
print(f"Samples     : MATLAB rows {rows[0]}:{rows[-1]}  -> Python rows {t0}:{t0 + n_keep}, first {n_blank} zeroed")
print(f"Data        : {args.var}   coordinates: {coord_src}   co={args.co}  dt={args.dt}   sign flipped: {args.flip}\n")

# ---------------------------------------------------------------- Python reconstruction, same settings
data = np.asarray(load_mat(args.data)[args.var], dtype=np.float64)
PAS = data[t0:t0 + n_keep, :].copy()
PAS[:n_blank, :] = 0
if args.flip:
    PAS = -PAS                                     # match MATLAB's sign convention
assert coord.shape == (PAS.shape[1], 2), f"coord has {coord.shape[0]} rows, data has {PAS.shape[1]} channels"
theta = np.radians(args.theta_deg)

if args.backend == 'gpu':
    from tr_gpu import tr_gpu
    Img_p = tr_gpu(PAS, coord, zo, xo, yo, args.co, args.dt, theta)
else:
    from tr_cpp import time_reversal_reconstruction
    dx, dy, dz = xo[1] - xo[0], yo[1] - yo[0], zo[1] - zo[0]
    Img_p = time_reversal_reconstruction(PAS.astype(np.float32), coord.astype(np.float32),
                                         zo, xo, yo, args.co, args.dt, dx, dy, dz,
                                         zo[0], -xo[0], -yo[0], theta)
Img_p = np.asarray(Img_p, dtype=np.float32)
assert Img_p.shape == Img_m.shape, f"shape mismatch: Python {Img_p.shape} vs MATLAB {Img_m.shape}"


# ---------------------------------------------------------------- agreement
def agreement(a, b):
    a = a.astype(np.float64) / np.abs(a).max()
    b = b.astype(np.float64) / np.abs(b).max()
    mask = (np.abs(a) > 0.1) | (np.abs(b) > 0.1)
    d = a - b
    ka = np.unravel_index(np.argmax(np.abs(a)), a.shape)
    kb = np.unravel_index(np.argmax(np.abs(b)), b.shape)
    pa = np.array([zo[ka[0]], xo[ka[1]], yo[ka[2]]])
    pb = np.array([zo[kb[0]], xo[kb[1]], yo[kb[2]]])
    return dict(corr_all=np.corrcoef(a.ravel(), b.ravel())[0, 1],
                corr_sig=np.corrcoef(a[mask], b[mask])[0, 1],
                nrms_sig=np.linalg.norm(d[mask]) / np.linalg.norm(a[mask]),
                nsig=int(mask.sum()), pa=pa, pb=pb, off=np.linalg.norm(pa - pb))


print(f"{'compared as':22s} {'corr (whole)':>12s} {'corr (signal)':>14s} {'NRMS (signal)':>14s}")
results = {}
for label, a, b in (("signed raw", Img_m, Img_p),
                    ("positive part", np.clip(Img_m, 0, None), np.clip(Img_p, 0, None)),
                    ("abs(raw)", np.abs(Img_m), np.abs(Img_p))):
    r = agreement(a, b)
    results[label] = r
    print(f"{label:22s} {r['corr_all']:12.4f} {r['corr_sig']:14.4f} {r['nrms_sig']:14.4f}")

r = results['abs(raw)']
print(f"\nPeak (z, x, y) mm   MATLAB: {np.round(r['pa'], 3)}   Python: {np.round(r['pb'], 3)}   "
      f"offset {r['off']:.3f} mm")
if results['signed raw']['corr_sig'] < -0.5:
    print("\nNOTE: strongly NEGATIVE signed correlation - one version flips the signal sign "
          "(the MATLAB comment about adding a (-) to Receive). Compare 'abs(raw)' instead.")

# ---------------------------------------------------------------- picture: Y-Z slice through the MATLAB peak
try:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    ka = np.unravel_index(np.argmax(np.abs(Img_m)), Img_m.shape)
    sm = np.abs(Img_m[:, ka[1], :]) / np.abs(Img_m).max()
    sp = np.abs(Img_p[:, ka[1], :]) / np.abs(Img_p).max()
    zr = slice(max(ka[0] - 60, 0), min(ka[0] + 60, len(zo)))
    ext = [yo[0], yo[-1], zo[zr][0], zo[zr][-1]]
    fig, axs = plt.subplots(1, 3, figsize=(15, 5))
    for ax, im, title, cm, lim in ((axs[0], sm[zr], 'MATLAB (abs, normalized)', 'hot', (0.5, 1)),
                                   (axs[1], sp[zr], 'Python (abs, normalized)', 'hot', (0.5, 1)),
                                   (axs[2], sm[zr] - sp[zr], 'MATLAB - Python', 'coolwarm', (-0.3, 0.3))):
        h = ax.imshow(im, extent=ext, origin='lower', aspect='auto', cmap=cm, vmin=lim[0], vmax=lim[1])
        ax.set_title(title); ax.set_xlabel('y [mm]'); ax.set_ylabel('z [mm]')
        plt.colorbar(h, ax=ax, fraction=0.046)
    plt.tight_layout()
    plt.savefig('compare_matlab.png', dpi=130)
    print("\nSaved compare_matlab.png (Y-Z slice through the MATLAB peak)")
except Exception as e:
    print(f"(figure skipped: {e})")