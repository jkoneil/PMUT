# TR Reconstruction Package (V2)
PMUT Photoacoustic Reconstruction using Time Reversal algorithm
Runs on an NVIDIA GPU (CuPy) when one is available, or on the CPU (C++/OpenMP) otherwise. The result can open automatically in 3D Slicer.

## Setup instructions

1. **Install Python** (3.10 or newer) from python.org. During install, check **"Add python.exe to PATH"**. Also install 3D Slicer. 

2. **Create and activate a virtual environment** in the PMUT folder:
   ```bat
   cd C:\path\to\PMUT
   python -m venv venv
   venv\Scripts\activate.bat
   ```
   Your prompt should now start with `(venv)`. Run the `activate.bat` line again each time you open a new Command Prompt.

3. **Install packages** (with the venv active):
   ```bat
   python -m pip install --upgrade pip
   pip install -r TR\TR_Recon_Package_V2\requirements.txt
   ```
   If the GPU backend later complains about missing CUDA libraries, install CuPy with its bundled CUDA toolkit instead:
   ```bat
   pip install "cupy-cuda12x[ctk]"
   ```

4. **Build the CPU (C++) backend** (optional; needed for `--backend cpu` or when there's no GPU). This needs **Visual Studio Build Tools** with the "Desktop development with C++" workload installed.
   ```bat
   cd TR\TR_Recon_Package_V2\tr_cpu
   python setup.py build_ext --inplace
   cd ..
   ```

5. **Run a reconstruction** (from `TR\TR_Recon_Package_V2`):
   ```bat
   python TRHexArray3D_gpu.py --data ..\Processed\d3_PMUT_61_channels_400.mat
   ```

## To run on MATLAB
Open process_dataset.m, click Run

**Paths given to `--data` are relative to this folder** (the script `cd`s into its own folder when it starts), not to wherever you ran the command from.

## Usage

```bash
python3 TRHexArray3D_gpu.py --data <file.mat>                  # auto: GPU if available, else CPU
python3 TRHexArray3D_gpu.py --data <file.mat> --t0-row 100     # override time zero (default 96)
python3 TRHexArray3D_gpu.py --data <file.mat> --backend cpu    # force CPU (or --backend gpu)
python3 TRHexArray3D_gpu.py --data <file.mat> --no-slicer      # don't open 3D Slicer
```

| Argument      | Default                                | Meaning |
|---------------|----------------------------------------|---------|
| `--data`      | **required**                           | Dataset `.mat` file. Must contain a variable named `data_filt`. |
| `--t0-row`    | `t0_row` in the script (currently 96)  | Row of `data_filt` treated as time zero (0-based). |
| `--backend`   | `auto`                                 | `auto` uses the GPU if CuPy and an NVIDIA GPU are found, otherwise the CPU. |
| `--no-slicer` | off (Slicer opens)                     | Skip writing to / opening 3D Slicer's viewer. |

## Important defaults and assumptions

All of these are set in the **PARAMETERS** section of `TRHexArray3D_gpu.py`. Edit them there.

**Input data**
- **Only `data_filt` is used.** This is the filtered signal from the `.mat` file, shaped `(time samples, channels)`. Other variables in the file (for example `data_raw`) are ignored.
- **Time zero is row 96 of `data_filt`** (`t0_row = 96`, 0-based, so row 97 in MATLAB). Everything before it is dropped. This row was chosen by hand to match the laser firing / artifact onset for the current setup. If you change the acquisition setup or trigger delay, check this value or override it with `--t0-row`.
- **The first 0.8 mm is blanked** (`BLANK_MM = 0.8`). The first ~34 samples after time zero are set to zero to remove the laser/reverb artifact. Nothing shallower than ~0.8 mm will appear in the image.
- Only as many samples as needed to reach `zmax` are kept (~544 samples for 13 mm).

**Acquisition**
- Speed of sound `co = 1.5` mm/µs (water at room temperature).
- Time step `dt = 0.016` µs (**62.5 MHz** sampling). If the sampling rate changes, update this, or depths will be wrong.

**Sensor geometry**
- Sensor positions come from `coordsHex61_2mm.txt` (61 PMUT centers, x and y). The file is in **µm**; the code multiplies by 0.001 to get mm.

**Image grid**
- x, y: −7 to +7 mm, voxel size 0.05 mm
- z (depth): 0 to 13 mm, voxel size 0.025 mm
- Grid size ≈ 521 × 281 × 281 voxels (z, x, y)
- `ThetaMax = π/6` (30°): each sensor only contributes within a ±30° cone below it

## Outputs

| File | Contents |
|------|----------|
| `img_reconstruction.npy` | Raw reconstructed volume, shape `(z, x, y)`, signed values. |
| `slicer/img_slicer.npz` | Envelope (Hilbert transform along depth) of the volume, plus origin, spacing and dataset name, for 3D Slicer. |
| `slicer/.slicer_watching` | Heartbeat file written by Slicer while it is open (internal). |

The script also prints a short result summary: the **peak position** (z, x, y in mm) and the **−6 dB widths** (axial, lateral X, lateral Y). These are measured on `|raw image|`.

These outputs are generated on every run and are in `.gitignore`.

## Files

### `TRHexArray3D_gpu.py` (main script)
Loads the dataset, crops it at time zero, blanks the artifact, runs the reconstruction on the chosen backend, prints the peak and resolution summary, saves the outputs, and opens (or updates) 3D Slicer. Run it as shown in **Usage** above.

### `tr_gpu.py` + `tr_kernel.cu` (GPU backend)
- `tr_kernel.cu`: the CUDA kernel. One GPU thread per voxel: for each sensor, compute the distance to the voxel, look up the signal at the matching time (linear interpolation), and sum. This is a **gather** approach, so no two threads write to the same voxel.
- `tr_gpu.py`: Python wrapper. Compiles the kernel at runtime with CuPy (the first call is slower because it compiles), copies data to the GPU, launches the kernel and returns a NumPy array.
- Requires an NVIDIA GPU and CuPy.

### `tr_cpu/` (CPU backend)
- `tr_reconstruction.cpp`: C++ implementation, parallelized over sensors with OpenMP. It uses a **scatter** approach: for each sensor and time step, the signal is spread over a spherical shell and averaged per voxel.
- `setup.py`: builds the C++ into a Python module named `tr_cpp`.

Build once per machine, and again after any edit to the `.cpp`:
```bash
cd tr_cpu
python3 setup.py build_ext --inplace
```
This produces `tr_cpp.*.so` (Mac) or `tr_cpp.*.pyd` (Windows) next to the source. A build from one OS will not work on the other.

Build requirements: `pybind11`, `setuptools` and a C++ compiler. On Mac you also need OpenMP from Homebrew (`brew install libomp`); `setup.py` expects it at `/opt/homebrew/opt/libomp` (Apple Silicon). On Windows, MSVC (Visual Studio Build Tools) is required.

### `slicer/` (3D Slicer viewer)
- `slicer_watch.py`: runs inside Slicer. The main script launches Slicer with it the first time. It checks once a second for a new `img_slicer.npz` and, when one appears, clears the scene and reloads it, so each new reconstruction updates the same Slicer window. It also writes the `.slicer_watching` heartbeat file, which is how the main script knows Slicer is already open and doesn't launch a second copy.
- `load_recon_into_slicer.py`: loads `img_slicer.npz` into Slicer. It sets voxel spacing and origin in mm, shows grey slice views windowed to −6 dB, and adds a red-orange-yellow 3D volume rendering above −6 dB. Display settings at the top of the file:
  - `SHOW_FROM = 0.5`: only show voxels above this fraction of the peak (0.5 = −6 dB).
  - `USE_VOLUME_RENDERING = True`: show the 3D volume rendering.
  - `CLIP_NEGATIVE = True`: hide negative values. This has no effect on the envelope, which is never negative.

Both scripts must stay in `slicer/` together. Slicer is found automatically in the standard install location; set the environment variable `SLICER_EXE` to its path if it's installed elsewhere.

You can also load a result by hand from Slicer's Python console:
```python
p = r"<path to>/slicer/load_recon_into_slicer.py"
exec(open(p).read(), {"__file__": p})
```

## Dependencies

- Always: `numpy`, `scipy`
- GPU backend: `cupy` (matching your CUDA version) and an NVIDIA GPU
- CPU backend build: `pybind11`, `setuptools`, a C++ compiler with OpenMP
- Viewer: [3D Slicer](https://www.slicer.org/) (optional; use `--no-slicer` without it)











When calling from MATLAB : 

Expects Python code at PMUT/venv

cd /d C:\wherever\they\put\PMUT
python -m venv venv
venv\Scripts\activate.bat

python -m pip install --upgrade pip
pip install numpy scipy matplotlib scikit-image pybind11
pip install cupy-cuda12x

To build the CPU module : 
cd TR\TR_Recon_Package_V1
python setup.py build_ext --inplace



## Files needed to run

Download the TR folder

| File | Purpose |
|---|---|
| `TRHexArray3D_gpu.py` | Main program |
| `coordsHexagonal0p5mm.txt` | Sensor positions |
| `tr_gpu.py` | GPU reconstruction (Python side) |
| `tr_kernel.cu` | GPU reconstruction (CUDA kernel) |
| `tr_cpp/` (folder) | CPU reconstruction source code |
| `setup.py` | Builds the CPU module (`python setup.py build_ext --inplace`) |
| `load_recon_into_slicer.py` | Loads the result into 3D Slicer |
| `slicer_watch.py` | Keeps Slicer open and reloads new results |
| `requirements.txt` | Python packages to install |

Plus at least one data file in `TR/Processed/` (a `.mat` file containing `data_raw`).

Keep the folder structure:

    PMUT/
    └── TR/
        ├── Processed/              <- data (.mat)
        └── TR_Recon_Package_V1/    <- files above


If a new experiment changes:
medium -- change speed of sound
sampling interval dt = 0.016
Detection past ~13mm or closer than ~1mm 
Might need to adjust hard-coded values, dt and co, zmax, BLANK_MM


If you manually open 3D slicer before running the program, you need to go to the python console in slicer and open the slieer_watch file : 
p = "/path/slicer_watch.py"
exec(open(p).read(), {"__file__": p})





MATLAB : 

## Data processing pipeline

Raw Verasonics data goes through three steps, all run by `process_dataset.m`:

| Step | Function | Input | Output (in `Processed/`) |
|---|---|---|---|
| 1. Average | `PA_average_dataset.m` | Raw dataset folder (frames + time tags) | `<name>_<N>_Averaged.mat` — frames averaged per MUX (`data_avg`) |
| 2. Map & merge | `PA_map_and_merge.m` | `<name>_<N>_Averaged.mat` | `<name>_PMUT_61_channels_64.mat` — 61-channel data (`data_raw`, `data_filt`, `*_interp`) |
| 3. Reconstruct | `TR/TR_Recon_Package_V1/TRHexArray3D_gpu.py` | `<name>_PMUT_61_channels_64.mat` | 3D image, shown in 3D Slicer |

### Running it

1. Open `process_dataset.m` in MATLAB and click **Run**.
2. In the folder browser, select one **dataset folder** (e.g. `pmut_#46_hair_1`).
3. Wait — progress is printed for each step, and the result opens in 3D Slicer.

The dataset name is taken from the folder name chosen at acquisition; nothing needs to be edited per dataset.

### Folder structure

**Raw data** (from the Verasonics, one folder per day, one subfolder per dataset):

    Data_09252026/
    └── pmut_#46_hair_1/                  <- select this folder
        ├── pmut_#46_hair_1_timetag/        Verasonics time tags (Timetag_1.mat, ...)
        ├── NI_timetag/                     NI card time tags (time_tag_pmut_#46_hair_1_1.mat, ...)
        └── pmut_#46_hair_1/                raw frames (Frame_1.mat, Frame_2.mat, ...)

Dataset naming: `pmut_#<device>_<target>_<n>`, e.g. `pmut_#46_hair_1` = device #46, hair target, first dataset.

**Processing folder** (code and outputs, kept together):

    <processing folder>/
    ├── process_dataset.m             run this
    ├── PA_average_dataset.m          step 1
    ├── PA_map_and_merge.m            step 2
    ├── Processed/                    outputs of steps 1 and 2 (created automatically)
    ├── TR/TR_Recon_Package_V1/       step 3: Python reconstruction
    └── venv/                         Python environment (see Setup)

The raw data can stay anywhere (local drive or NAS); it is only read, never modified.

### Settings (top of `process_dataset.m`)

| Setting | Default | Meaning |
|---|---|---|
| `num_avg` | 400 | Frames averaged per MUX |
| `openSlicer` | true | Show the result in 3D Slicer |
| `pyOptions` | `''` | Extra options for the reconstruction (e.g. `'--zmax 8'`) |

Hardware constants (Verasonics channels `[1, 61, 68, 128, 129, 189, 196, 256]`, 8 NI time-tag files, and the MUX-to-pMUT lookup table for the new die batch) are inside the functions and only change if the wiring or pMUT batch changes.

### Notes

- `data_filt` (11–16 MHz band-pass) is saved for reference; the reconstruction uses `data_raw` with its own 12 MHz low-pass filter.
- `.mat` files are saved with `-v7` so Python can read them.
- The original scripts (`YTang_PA_Data_Quick_AveragingV3.m`, `Map_and_Merge_V6.m`, `TRHexArray3D1mmpMUT_TK.m`) are unchanged and can still be used manually.