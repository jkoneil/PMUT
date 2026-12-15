# TR Reconstruction Package (V2)
PMUT photoacoustic reconstruction using the time-reversal (universal back-projection) algorithm.
Runs on an NVIDIA GPU (CuPy) when one is available, or on the CPU (C++/OpenMP) otherwise.
The whole pipeline (raw Verasonics data → averaged → 61 channels → 3D image) can be run from a MATLAB GUI.

## Folder structure

Keep this layout. Folder names other than `PMUT` matter: the code finds everything relative to itself.

    PMUT/                              (any name)
    ├── venv/                          Python environment (created during setup, not shared)
    └── TR/
        ├── pmut_gui.m                 MATLAB GUI: run this
        ├── process_dataset.m          same pipeline without the GUI
        ├── PA_average_dataset.m       step 1: average frames by MUX
        ├── PA_map_and_merge.m         step 2: map & merge to 61 channels
        ├── quick_3D_visualization.m   MATLAB 3D view of the processed data
        ├── hex61_1mm.mat              element coordinates, one file per array size
        ├── hex61_1p5mm.mat            (any file named hex61_*.mat appears in the GUI)
        ├── hex61_2mm.mat
        ├── Processed/                 outputs of steps 1-2 (created automatically)
        └── TR_Recon_Package_V2/       Python reconstruction (this package)
            ├── TRHexArray3D_gpu.py    main script
            ├── tr_gpu.py, tr_kernel.cu  GPU backend
            ├── tr_cpu/                CPU backend (C++ source + setup.py)
            ├── slicer/                3D Slicer viewer scripts
            └── requirements.txt

Raw data can stay anywhere (local drive or NAS); it is only read, never modified.

## Setup (once per computer)

1. **Install Python** (3.10 or newer) from python.org. During install, tick **"Add python.exe to PATH"**.
   Optional: install 3D Slicer

2. **Check the GPU** (skip on a Mac): run `nvidia-smi`. The "CUDA Version" in the top right should be 12.x.

3. **Create and activate a virtual environment** in the PMUT folder (Command Prompt):
   ```bat
   cd /d C:\path\to\PMUT
   python -m venv venv
   venv\Scripts\activate.bat
   ```
   The prompt now starts with `(venv)`. Run the `activate.bat` line again in each new Command Prompt.
   MATLAB does **not** need the venv activated; it runs `venv\Scripts\python.exe` directly.

4. **Install packages** (with the venv active):
   ```bat
   python -m pip install --upgrade pip
   pip install -r TR\TR_Recon_Package_V2\requirements.txt
   pip install cupy-cuda12x
   ```
   If the GPU backend later complains about missing CUDA libraries, use `pip install "cupy-cuda12x[ctk]"` instead.
   On a Mac (no NVIDIA GPU) skip CuPy.

5. **Build the CPU (C++) backend** (needed for `--backend cpu`, or on a computer without an NVIDIA GPU).
   Windows needs **Visual Studio Build Tools** with "Desktop development with C++"; a Mac needs `brew install libomp`.
   ```bat
   cd TR\TR_Recon_Package_V2\tr_cpu
   python setup.py build_ext --inplace
   cd ..
   ```
   This makes `tr_cpp.*.pyd` (Windows) or `tr_cpp.*.so` (Mac) inside `tr_cpu/`, where the main script looks for it.
   Rebuild after any edit to the `.cpp`, and close running Python / Slicer first (Windows can't overwrite a loaded module).
   A build from one OS does not work on the other.

6. **Coordinate files**: put the `hex61_*.mat` files (variable `coords`, 61 × 2, in µm) in `TR/`.
   To make one from a text file of x y columns, in MATLAB:
   ```matlab
   coords = readmatrix('coordsHex61_2mm.txt'); coords = coords(:, 1:2);
   save('hex61_2mm.mat', 'coords');
   ```

## Running from MATLAB (GUI)

Type `pmut_gui` in the MATLAB Command Window (with `TR/` as the current folder or on the path).

| Field | Default | Meaning |
|---|---|---|
| Raw dataset folder | — | One dataset folder from the Verasonics (Browse...) |
| Frames averaged per MUX | 400 | Last N frames of each MUX are averaged. If fewer were recorded, all are used. |
| Time zero row | blank = 96 | Python row (0-based) of the laser-artifact onset; MATLAB row = this + 1 |
| Reconstruction backend | auto | `auto` = GPU if available, else CPU |
| Show result in | MATLAB (quick 3D) | MATLAB quick 3D view, 3D Slicer, or none |
| Array coordinates | the `2mm` file | Every `hex61_*.mat` in `TR/`. Used for **both** the reconstruction and the quick 3D view |
| Redo averaging + map & merge | off | Off: if `Processed/<name>_PMUT_61_channels_64.mat` exists, steps 1-2 are skipped and that file is reconstructed. On: rebuild it from the raw data (overwrites it). |

Click **Go**. The log shows each step, the exact Python command, and the result summary (peak position and −6 dB widths).

**Which folder to pick:** the dataset folder itself, not the day folder above it:

    Data_09252026/
    └── pmut_#46_hair_1/                  <- select this folder
        ├── pmut_#46_hair_1_timetag/        Verasonics time tags (Timetag_1.mat, ...)
        ├── NI_timetag/                     NI card time tags (time_tag_pmut_#46_hair_1_1.mat, ...)
        └── pmut_#46_hair_1/                raw frames (Frame_1.mat, Frame_2.mat, ...)


`process_dataset.m` runs the same pipeline without the GUI, not updated version - do not use (settings at the top: `num_avg`, `openSlicer`, `t0Row`, `pyOptions`).

## Data processing pipeline

| Step | Function | Input | Output (in `Processed/`) |
|---|---|---|---|
| 1. Average | `PA_average_dataset.m` | raw dataset folder (frames + time tags) | `<name>_<N>_Averaged.mat` (`data_avg`) |
| 2. Map & merge | `PA_map_and_merge.m` | `<name>_<N>_Averaged.mat` | `<name>_PMUT_61_channels_64.mat` (`data_raw`, `data_filt`, `*_interp`) |
| 3. Reconstruct | `TR_Recon_Package_V2/TRHexArray3D_gpu.py` | `<name>_PMUT_61_channels_64.mat` | 3D image + result summary |
| 4. View | `quick_3D_visualization.m` or 3D Slicer | | figures |

Steps 1-2 are Y. Tang's `YTang_PA_Data_Quick_AveragingV3.m` and `Map_and_Merge_V6.m` turned into functions:
the algorithm is unchanged, only the hardcoded dataset names and paths were removed. The originals can still be run by hand.

- The `_64` in the output name is a fixed label, **not** the number of averages (that is in the `_Averaged` file name).
- Step 2 always writes the same file name, so redoing a dataset **overwrites** its processed file. Keep copies of processed files you need elsewhere.
- `.mat` files are saved with `-v7` so Python can read them.
- Hardware constants (Verasonics channels `[1, 61, 68, 128, 129, 189, 196, 256]`, 8 NI time-tag files, and the MUX-to-pMUT lookup table for the new die batch) are inside the functions and only change if the wiring or pMUT batch changes.

## Running the reconstruction directly (command line)

From `TR\TR_Recon_Package_V2`, with the venv active:
```bat
python TRHexArray3D_gpu.py --data ..\Processed\pmut_#20_bead150_1_PMUT_61_channels_64.mat
```

| Argument | Default | Meaning |
|---|---|---|
| `--data` | **required** | Processed `.mat` file (must contain `data_raw`) |
| `--coords` | `hex61_2mm.mat` | Element coordinates `.mat` (variable `coords`, µm) |
| `--t0-row` | 96 (`t0_row` in the script) | Row treated as time zero (0-based) |
| `--backend` | `auto` | `auto`, `gpu` or `cpu` |
| `--no-slicer` | off (Slicer opens) | Don't write to / open 3D Slicer |

**Relative paths** (for `--data` and `--coords`) are relative to `TR_Recon_Package_V2`, because the script changes into its own folder when it starts. A full path always works; the GUI always passes full paths.
With no `--coords`, `hex61_2mm.mat` is looked for in `TR_Recon_Package_V2`, so keep a copy there for command-line use.

## Important defaults and assumptions

Set in the **PARAMETERS** section of `TRHexArray3D_gpu.py`; edit them there.

**Input data**
- **The reconstruction uses `data_raw`.** `data_filt` (11–16 MHz band-pass, from Map & Merge) is also saved but not used:
  the lab's earlier processed files did not have the 11–16 MHz filter applied, and `data_raw` reproduces those results exactly.
  Reconstructing `data_filt` instead gives a longer, ringing pulse (e.g. dataset #20: axial width 0.375 mm instead of 0.175 mm).
- **Time zero is row 96** (`t0_row = 96`, 0-based = MATLAB row 97), chosen to match the laser artifact onset for the current setup.
  If the acquisition setup or trigger delay changes, check it or override it with `--t0-row` / the GUI.
- **The first 0.8 mm is blanked** (`BLANK_MM = 0.8`, ~34 samples) to remove the laser/reverb artifact. Nothing shallower appears in the image.
- Only as many samples as needed to reach `zmax` are kept (~544 samples for 13 mm).

**Acquisition**
- Speed of sound `co = 1.5` mm/µs (water at room temperature).
- Time step `dt = 0.016` µs (62.5 MHz sampling). If the sampling rate changes, update this or depths will be wrong.

**Sensor geometry**
- From the `--coords` file (61 element centres, x and y, in µm; the code multiplies by 0.001 to get mm).
  It must match the device's aperture (1, 1.5 or 2 mm); the wrong file gives a badly blurred image.

**Image grid**
- x, y: −7 to +7 mm, voxel size 0.05 mm; z (depth): 0 to 13 mm, voxel size 0.025 mm
- Grid size ≈ 521 × 281 × 281 voxels (z, x, y)
- `ThetaMax = π/6` (30°): each sensor only contributes within a ±30° cone below it

**If a new experiment changes** the medium (speed of sound), sampling rate (`dt`), target depth (beyond ~13 mm or shallower than ~1 mm) or trigger timing,
adjust `co`, `dt`, `zmax`, `BLANK_MM` or `t0_row`.

## Outputs

| File | Contents |
|---|---|
| `img_reconstruction.npy` | Raw reconstructed volume, shape `(z, x, y)`, signed values |
| `slicer/img_slicer.npz` | Envelope (Hilbert transform along depth) of the volume, plus origin, spacing and dataset name, for 3D Slicer |
| `slicer/.slicer_watching` | Heartbeat file written by Slicer while it is open (internal) |

The script also prints a result summary: the **peak position** (z, x, y in mm) and the **−6 dB widths** (axial, lateral Y, lateral X),
measured on `|raw image|` through the brightest voxel, from the first to the last point ≥ 50 % of the peak (same method as the lab's MATLAB analysis).
The axial width is sensitive to the transducer's ringing: if a neighbouring lobe crosses 50 %, the width jumps by a lobe.

These outputs are regenerated on every run and are in `.gitignore`.

## Files

### `TRHexArray3D_gpu.py` (main script)
Loads the dataset, crops it at time zero, blanks the artifact, runs the reconstruction on the chosen backend,
prints the peak and resolution summary, saves the outputs, and opens (or updates) 3D Slicer.

### `tr_gpu.py` + `tr_kernel.cu` (GPU backend)
- `tr_kernel.cu`: the CUDA kernel. One GPU thread per voxel: for each sensor, compute the distance to the voxel,
  look up the signal at the matching time (linear interpolation), and sum. This is a **gather** approach, so no two threads write to the same voxel.
- `tr_gpu.py`: Python wrapper. Compiles the kernel at runtime with CuPy (the first call is slower because it compiles),
  copies data to the GPU, launches the kernel and returns a NumPy array.

### `tr_cpu/` (CPU backend)
- `tr_reconstruction.cpp`: C++ implementation (the lab's MATLAB algorithm), parallelized over sensors with OpenMP.
  It uses a **scatter** approach: for each sensor and time step, the signal is spread over a spherical shell and averaged per voxel.
- `setup.py`: builds the C++ into a Python module named `tr_cpp` (see Setup step 5).

CPU and GPU results agree closely (correlation ≈ 0.96–0.98 on signal voxels, peaks within one voxel); small differences come from scatter vs gather.

### `slicer/` (3D Slicer viewer)
- `slicer_watch.py`: runs inside Slicer. The main script launches Slicer with it the first time. It checks once a second for a new
  `img_slicer.npz` and reloads it, so each new reconstruction updates the same Slicer window. It also writes the `.slicer_watching`
  heartbeat, which is how the main script knows Slicer is already open.
- `load_recon_into_slicer.py`: loads `img_slicer.npz` into Slicer (spacing and origin in mm, grey slice views windowed to −6 dB,
  red-orange-yellow volume rendering above −6 dB). Settings at the top: `SHOW_FROM = 0.5`, `USE_VOLUME_RENDERING = True`, `CLIP_NEGATIVE = True`.

Slicer is found automatically in the standard install location; set the environment variable `SLICER_EXE` to its path if it is installed elsewhere.
If you open Slicer by hand before running, start the watcher from Slicer's Python console:
```python
p = r"<path to>/slicer/slicer_watch.py"
exec(open(p).read(), {"__file__": p})
```

### `quick_3D_visualization.m` (MATLAB view)
Y. Tang's `quick_3D_visualization_V6` as a function, called by the GUI. Shows the **processed data before reconstruction**:
the Hilbert envelope of each element's signal in a short time window, interpolated across the array face,
as a top-view maximum-intensity projection and a 3D volume (`volshow`, needs MATLAB R2022b or newer).
The GUI passes the data file, time zero (MATLAB row) and coordinates file. Everything else is as in the original and set inside the file:
signal window rows 690–720, layout rotation 45° (used for devices #18 and #31), top-view colour range `[0 150]`.
These were tuned for one dataset; edit them in the file for others.

## Dependencies

- Always: `numpy`, `scipy`
- GPU backend: `cupy` (matching your CUDA version) and an NVIDIA GPU
- CPU backend build: `pybind11`, `setuptools`, a C++ compiler with OpenMP
- MATLAB: Signal Processing Toolbox (band-pass filter in step 2); R2022b or newer for the quick 3D view
- Viewer: [3D Slicer](https://www.slicer.org/) (optional; use `--no-slicer` or "Show result in: None" without it)