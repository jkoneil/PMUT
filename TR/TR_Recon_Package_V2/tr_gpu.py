"""
GPU time-reversal reconstruction

Same physics as tr_reconstruction.cpp, but with the loops inverted:
  CPU (scatter): for sensor -> for time -> for shell angle -> add into voxel
  GPU (gather):  one thread per voxel -> for sensor -> look up signal at t = R/(co*dt)

No two threads write to the same voxel, so no atomics are needed.
"""

import os
import numpy as np

KERNEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "tr_kernel.cu")
_module = None


def _get_kernel():
    """Compile tr_kernel.cu once (CuPy/NVRTC) and cache the module."""
    global _module
    if _module is None:
        import cupy as cp
        with open(KERNEL_PATH, "r") as f:
            _module = cp.RawModule(code=f.read())
    return _module.get_function("tr_gather")


def tr_gpu(PASignal, coord, zo, xo, yo, co, dt, ThetaMax, block=128):
    """
    PASignal : (nT, nSens) array, cropped to time zero with the laser artifact blanked
    coord    : (nSens, 2) sensor positions in the file's units (x0.001 -> mm, as in the C++ code)
    zo,xo,yo : 1D coordinate arrays (mm), uniformly spaced
    Returns  : (nz, nx, ny) float32 numpy array
    """
    import cupy as cp

    nT, nSens = PASignal.shape
    nz, nx, ny = len(zo), len(xo), len(yo)

    # first difference along time, laid out [sensor][time] so each sensor's trace is contiguous
    sig = cp.asarray(PASignal, dtype=cp.float32)
    Receive = cp.ascontiguousarray(cp.diff(sig, axis=0).T)          # (nSens, nT-1)

    sx = cp.asarray(coord[:, 0] * 0.001, dtype=cp.float32)
    sy = cp.asarray(coord[:, 1] * 0.001, dtype=cp.float32)

    img = cp.empty((nz, nx, ny), dtype=cp.float32)

    kernel = _get_kernel()
    grid = ((ny + block - 1) // block, nx, nz)

    kernel(grid, (block,), (
        Receive, sx, sy, img,
        np.int32(nSens), np.int32(nT - 1), np.int32(nz), np.int32(nx), np.int32(ny),
        np.float32(xo[0]), np.float32(yo[0]), np.float32(zo[0]),
        np.float32(xo[1] - xo[0]), np.float32(yo[1] - yo[0]), np.float32(zo[1] - zo[0]),
        np.float32(1.0 / (co * dt)), np.float32(np.tan(ThetaMax)),
    ))
    return cp.asnumpy(img)
