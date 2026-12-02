# Installation details

For the recommended Pixi global installation and updates, see the
[README](../README.md#quick-start). This guide covers alternative methods, notebook
environments, editable source installs, and dependency details.

- [One-line installer](#one-line-installer-script-no-conda-or-pixi-needed)
- [Updating an installer workspace](#updating-an-installer-workspace)
- [Conda / mamba](#using-conda--mamba)
- [pip / uv](#using-pip--uv)
- [Notebook environments](#headless--notebooks-with-pixi)
- [Jupyter / VS Code kernel setup and troubleshooting](#jupyter-and-vs-code-kernel-setup)
- [Editable Pixi installs, including Windows](#editable-install-with-pixi-recommended)
- [Extras](#extras)
- [HDF5 and compression performance](#performance-install-the-hdf5-stack-from-conda-forge)
- [Reading compressed output](#output-compression-lz4-default--reading-nexus-outside-xdart)
- [Tests and packaging](#tests-and-packaging)
- [Published releases and updates](#published-releases-and-updates)

## One-line installer script (no conda or pixi needed)

Installs everything — Python, the fast HDF5/compression stack, and xdart — in one
step, into its own folder, without touching any existing Python or conda setup.

```bash
# macOS / Linux
curl -fsSL https://raw.githubusercontent.com/v-thampy/xdart/main/scripts/install_xdart.sh | bash
```

```powershell
# Windows (PowerShell)
powershell -ExecutionPolicy Bypass -c "irm https://raw.githubusercontent.com/v-thampy/xdart/main/scripts/install_xdart.ps1 | iex"
```

- **Needs nothing preinstalled** — no conda, no Python. It bootstraps a
  self-contained [pixi](https://pixi.sh) workspace under `~/.local/share/xdart`
  (`%LOCALAPPDATA%\xdart` on Windows) and never edits your shell config or an
  existing conda install.
- **Fast by construction** — it uses the conda-forge builds of the HDF5/compression
  stack (the fastest Eiger bitshuffle/LZ4 decode) and of the GUI's compiled
  xrayutilities (with its NumPy pin), plus `xdart[gui]` from PyPI, resolved in one
  solve with a lockfile. This is the same layering the manual conda steps below
  do — only assembled for you.
- **Launch** with `xdart`. **Upgrade** using the [private-workspace instructions below](#updating-an-installer-workspace).
- **Extras**: set `XDART_EXTRAS` before the command, e.g.
  `curl -fsSL … | XDART_EXTRAS="gui,notebook" bash` on macOS/Linux.
- **Folders**: `XDART_INSTALL_ROOT` chooses the workspace folder. On macOS/Linux,
  `XDART_BIN_DIR` chooses where the `xdart` launcher goes (default `~/.local/bin`).
- If `xdart` launches an old version, run `hash -r` (or open a new terminal) — the
  installer prints the specifics when it detects a shadowing install.

## Updating an installer workspace

The **one-line installer** creates a private Pixi workspace, so it is updated
separately from global environments: `pixi global update` does not touch it. Use **Help → Check for Updates…** (xdart
closes, a progress window shows the update, and **Restart xdart** opens the new version; on Linux xdart
reopens itself. At startup a scrollable changelog offers **Update** or **Cancel**, with no countdown), or close xdart
and update the workspace directly (default installation paths shown):

```bash
# macOS / Linux
~/.local/share/xdart/pixi/bin/pixi update --manifest-path ~/.local/share/xdart/pixi.toml
```

```powershell
# Windows (PowerShell)
& "$env:LOCALAPPDATA\xdart\pixi\bin\pixi.exe" update --manifest-path "$env:LOCALAPPDATA\xdart\pixi.toml"
```

**If an older installer workspace stops updating at xdart 1.1.4, refresh the workspace manifest.**
A workspace created before xdart 1.2 can lack the NumPy pin needed by newer GUI and RSM releases.
Both **Help → Check for Updates…** and `pixi update` reuse the workspace's existing manifest. Re-run the
[one-line installer](#one-line-installer-script-no-conda-or-pixi-needed): it rewrites the
workspace's manifest and installs the current release, and later updates then work as described
above. Or move to the recommended [Pixi global installation](../README.md#quick-start), then
delete the old workspace folder (`~/.local/share/xdart`, or `%LOCALAPPDATA%\xdart` on Windows)
and, on macOS/Linux, its `~/.local/bin/xdart` launcher, so that it cannot shadow the global one.

## Using conda / mamba

The classic path: a **fresh conda environment** with the conda-forge compiled I/O
stack, plus `xdart` from PyPI. No conda yet? Install one first (pick either):

- **[Miniforge](https://github.com/conda-forge/miniforge)** — recommended;
  conda-forge by default, smaller, ships `mamba`.
- **[Miniconda](https://www.anaconda.com/download/success)** — Anaconda's minimal
  distribution.

On Windows, open the "Miniforge Prompt" / "Anaconda Prompt" the installer created;
on macOS / Linux, open a regular terminal (the installer wires `conda`/`mamba` into
your shell).

```bash
# 1. create + activate a fresh env (use `conda` in place of `mamba` if you prefer —
#    mamba is just the faster solver)
mamba create -n xrd python=3.13 -y
mamba activate xrd

# 2. the qualified conda-forge I/O, Qt and numerical stack,
#    then the xdart GUI from PyPI
mamba install -c conda-forge h5py hdf5plugin==7.1.0 fabio==2025.10.0 hdf5 blosc c-blosc2 lz4-c scipy==1.18.1 "numexpr==2.14.2=py*" silx==3.1.3 pyside6==6.11.1 numpy==2.5.1 xrayutilities==1.7.12
pip install "xdart[gui]"
```

then launch with `xdart`. (Already have an environment? Just run step 2 in it.)
The GUI's Stitch and RSM tools need `xrayutilities` 1.7.12, which is compiled. Take
it, and the NumPy version it is pinned with, from conda-forge as shown. `pip` then
finds these already installed. Keep PySide6 from conda-forge too; mixing its
PyPI wheel with the conda native stack can abort the process.

## Using pip / uv

Requires **Python ≥ 3.13**. Python **3.13** is the default used by the Pixi
workspaces, installer scripts, and CI. `xdart` is a normal PyPI package:

```bash
pip install "xdart[gui]"          # the xdart GUI + reduction core
uv tool install "xdart[gui]"      # isolated GUI install
```

then launch with `xdart`. Note the Eiger bitshuffle/LZ4 decode is measurably slower
with the pure-pip HDF5 wheels than the conda-forge builds
([see below](#performance-install-the-hdf5-stack-from-conda-forge)), and
lz4-compressed outputs need `hdf5plugin` (a base dep) to read outside xdart.

A pip GUI install is **best-effort**. The supported GUI installations are the
[Pixi global installation](../README.md#quick-start), the one-line installer and
the conda route above. `xdart[gui]` includes `xrayutilities==1.7.12`, which has no
macOS Apple Silicon wheel, so pip builds it from source there, which needs
compilers. Its wheels also bundle an OpenMP runtime that can abort beside
conda-forge libraries in a mixed environment. The headless `pip install xdart`
below is unaffected.

The GUI installation includes **[NeXpy](https://nexpy.github.io/nexpy/)** for opening
processed NeXus results and
**[silx view](https://silx.readthedocs.io/en/stable/applications/view.html)** for
general HDF5 browsing. Both run in separate
windows using the same installed environment; no extra viewer environment is
needed. Double-click a processed `.nexus` result in the Data Browser to open it
in NeXpy; silx view is in the Tools below the Data Browser. Advanced executable overrides
are `XDART_NEXPY_EXECUTABLE` and `XDART_SILX_EXECUTABLE` (absolute executable
paths, not shell commands).

**Headless core only** (no Qt anywhere, `import xrd_tools`):

```bash
pip install xdart
```

## Headless / notebooks with pixi

For notebook analysis or batch scripts, a pixi workspace gives you the same fast
stack **plus a lockfile** that makes the environment reproducible — a drop-in
replacement for a per-project conda/mamba env. Existing conda envs keep working;
this is an option, not a migration.

```bash
mkdir my-analysis && cd my-analysis
pixi init -c conda-forge
pixi add python=3.13 h5py hdf5plugin fabio hdf5 blosc c-blosc2 lz4-c jupyterlab
pixi add --pypi "xdart[notebook,fitting]"
pixi run jupyter lab
```

- The env lives in `./.pixi/` next to the notebooks; commit `pixi.toml` +
  `pixi.lock` and anyone (including future-you) reproduces the exact env with one
  `pixi install`.
- Add `[rsm]` via conda where possible — `pixi add xrayutilities==1.7.12 numpy==2.5.1` (conda-forge)
  avoids the missing macOS-arm64 PyPI wheels.
- `pixi run python script.py` runs a headless batch script; `pixi shell` in the
  workspace is the equivalent of `conda activate`.

**Shared beamline environment (VS Code).** A pixi env is a normal prefix
(`<workspace>/.pixi/envs/default/bin/python`), so the one-shared-env /
many-user-directories pattern maps 1:1. Put **one** pixi workspace at a shared path
(e.g. `/shared/xrd-env/` — its `pixi.toml`, `pixi.lock`, and `.pixi/`); users open
their own notebook folders in VS Code and select that env's `bin/python` as the
interpreter/kernel. Automatic discovery can miss a Pixi environment outside the
open folder; see [kernel setup and troubleshooting](#jupyter-and-vs-code-kernel-setup).
An administrator can register the shared environment by name:

```bash
cd /shared/xrd-env && pixi run python -m ipykernel install --prefix /usr/local \
    --name xdart --display-name "XRD Tools (shared)"
```

Admins update the shared env with `pixi update` in that directory; the lockfile
rebuilds it identically on a new machine (`pixi install`).

## Marimo notebooks

The GUI installation (conda or `pip install "xdart[gui]"`) includes both Jupyter
and marimo. For a headless installation, add `pip install "xdart[notebook]"`.
Open an exported marimo notebook with the explicit route:

```bash
xdart-notebook --marimo results.py
```

This edits an existing `.py` notebook in xdart's Python environment without
creating a separate sandbox. Append marimo edit options as needed. Ordinary
`xdart-notebook` arguments still open JupyterLab; a filename does not select
the frontend automatically.

## Jupyter and VS Code kernel setup

Use your [editable Pixi checkout](#editable-install-with-pixi-recommended) or a
[notebook Pixi workspace](#headless--notebooks-with-pixi). The editable checkout
already includes `ipykernel`, `ipywidgets`, `anywidget`, and the other notebook
dependencies. The Pixi global GUI installation (the conda package) includes them
too: run `xdart-notebook` to start its JupyterLab, or `xdart-notebook
--register-kernel` once to register it as **Python (xdart)** for VS Code. Pixi
global exposes only xdart's own commands, so `jupyter` itself is not on PATH
there. A plain `pip install xdart` needs `pip install "xdart[notebook]"` first.

### Register and select the kernel

From the workspace directory, register its Python once per machine:

```bash
pixi run --locked python -m ipykernel install --user --name xdart-pixi --display-name "Python (xdart Pixi)"
```

This uses the existing Pixi environment and its installed `xdart` / `xrd_tools`.
Registration persists across ordinary code updates; repeat the command if you
move the workspace. If you use multiple workspaces, give each a distinct
`--name` and `--display-name`.

In VS Code:

1. Install or update Microsoft's **Python** and **Jupyter** extensions; keep
   **Python Environments** updated too if installed.
2. Open the notebook and choose **Select Kernel → Select Another Kernel →
   Jupyter Kernels → Python (xdart Pixi)**. The registered name appears under
   **Jupyter Kernels**, not necessarily in **Python Environments**.
3. Click **Run All** to initialize plots and widgets, then save the notebook
   with the chosen kernel. Use this kernel for **Analyze Results** exports too.

An older kernel named `xdart` may point to a different Conda environment. To
verify the selected kernel, run this in a notebook cell:

```python
import sys
import xrd_tools
print(sys.executable)
print(xrd_tools.__file__)
```

The executable should be inside the intended workspace's `.pixi/envs/default`
directory (`bin/python` on macOS/Linux, `python.exe` on Windows). For an editable
checkout, `xrd_tools.__file__` should point into that checkout's `src/xrd_tools`.

### If the Pixi kernel is missing

1. Confirm the registration command above completed successfully in the intended
   workspace.
2. Open VS Code's **Extensions** view and update **Python**, **Python Environments**
   (if installed), and **Jupyter**, all published by Microsoft.
3. Save your work, **fully quit VS Code and reopen it**, then open the notebook
   and return to **Select Another Kernel → Jupyter Kernels**. Extension updates
   and a full restart can resolve discovery problems even when registration
   already succeeded; **Developer: Reload Window** may not be sufficient.
4. If it is still absent, use **Python: Select Interpreter → Enter Interpreter
   Path…** from the Command Palette and choose the workspace's Python executable
   shown above, then revisit the notebook kernel picker.

See [VS Code's kernel-selection guide](https://code.visualstudio.com/docs/datascience/jupyter-kernel-management)
and [Pixi's VS Code guide](https://pixi.prefix.dev/latest/integration/editor/vscode/).

### Plots, widgets, and compressed results

The example notebooks and new **Analyze Results** exports default to interactive
Matplotlib using `%matplotlib widget` (equivalent to `%matplotlib ipympl`).
`ipympl` is already included in the editable Pixi workspace and notebook extra.
Run the backend setup before importing `matplotlib.pyplot`; restart the kernel
after changing backends. For headless execution, set
`XDART_NOTEBOOK_BACKEND=inline` before launching Jupyter. This setting affects
Matplotlib only; Plotly plots have their own zoom and hover controls.
See the [ipympl guide](https://matplotlib.org/ipympl/index.html).

Interactive widgets such as `xrd_tools.gui.widgets.PatternViewer` need a running
kernel and their setup cells executed. A saved notebook preview alone cannot
respond to controls. When reading compressed NeXus results, register the
installed HDF5 filters before reading data:

```python
import hdf5plugin
```

To use JupyterLab instead, run `pixi run --locked jupyter lab` from the workspace.

## Extras

The base install is **headless / scriptable** (`core`, `io`, `integrate`,
`viz`). Domain-specific features live behind [PEP 621
extras](https://peps.python.org/pep-0621/) so the dependency footprint stays
modest for batch / pipeline / CI use:

| Extra        | What it enables                                          | Packages                                                    |
| ------------ | -------------------------------------------------------- | ----------------------------------------------------------- |
| *(base)*     | `core`, `io`, `integrate`, `viz` — headless / batch      | numpy, scipy, pandas, xarray, h5py, hdf5plugin, nexusformat, fabio, tifffile, silx, pyFAI, pyyaml, joblib, natsort, matplotlib, plotly |
| `[gui]`      | the `xdart` desktop GUI **+ its analysis tools, external viewers, and notebooks** (bundles `[fitting]` + `[rsm]` + `[notebook]`) | PySide6, pyqtgraph, qtawesome, imagecodecs, imageio, lmfit, pymatgen, xrayutilities, pyevtk, nexpy, notebook packages below (silx already in base) |
| `[fitting]`  | `analysis.fitting.*` — peak / phase / strain fitting     | lmfit, pymatgen                                             |
| `[rsm]`      | `rsm.*` — reciprocal-space mapping, VTK export           | xrayutilities, pyevtk                                       |
| `[notebook]` | Jupyter and marimo environments                           | ipywidgets, anywidget, ipyfilechooser, ipykernel, ipympl, jupyterlab, nbformat, marimo |
| `[all]`      | everything except dev                                    | `xdart[fitting,rsm,gui,notebook]`                       |
| `[dev]`      | test / build / release tooling                           | pytest, pytest-timeout, pytest-xdist, build, twine, imagecodecs |

Extras compose. `[gui]` already bundles `[fitting]` + `[rsm]` + `[notebook]` — the GUI surfaces
Peak/Phase Fitting, the Grazing/GI/RSM workflow, and notebook export — so `pip install "xdart[gui]"`
(and the conda package) give you the **complete** GUI with no missing-dependency prompts.

> **Tip — use [`uv`](https://docs.astral.sh/uv/) if you have it.** It is a
> drop-in pip replacement that is typically 10–100× faster on cold installs.
> With the scientific-stack dependency tree (pyFAI, h5py, silx, PySide6, …)
> that is often the gap between a fresh-env install finishing in a few
> seconds vs. several minutes. `pip install uv` (or `brew install uv` /
> `winget install astral-sh.uv`), then prefix the commands with `uv `.

## Performance: install the HDF5 stack from conda-forge

Compressed detector data — Eiger `_master.h5` files use bitshuffle+LZ4 — is
decompressed by the native HDF5 filter libraries, and that read is a large part
of processing time. The pure-pip `h5py` / `hdf5plugin` wheels bundle a generic
(non-SIMD) filter build that decompresses Eiger frames noticeably slower
(~1.7× on Apple Silicon in our tests, e.g. a 651-frame Int-1D scan 25 s → 19 s).
For best performance, install the HDF5 stack from **conda-forge** rather than
pip:

```bash
conda install -c conda-forge h5py hdf5plugin fabio hdf5 blosc c-blosc2 lz4-c
```

This only affects raw-frame read speed — pyFAI integration and the writer are
unchanged. A pure-pip install works correctly, just slower on compressed
detector data.

## Output compression (lz4 default — reading `.nexus` outside xdart)

xdart writes the integrated 1D/2D stacks with **lz4+shuffle** by default (fast,
hdf5plugin filter 32004; ~gzip-class size). **Reading those `.nexus` files requires
`hdf5plugin`** — a base dependency, so any xdart environment reads them
fine. To read them with **stock h5py elsewhere** (a collaborator's plain notebook,
a third-party tool, long-term archival) either install `hdf5plugin`, or write
portable files by setting the compression before launch:

```bash
XDART_INTEGRATED_COMPRESSION=gzip xdart   # gzip+shuffle — readable by any stock h5py
XDART_INTEGRATED_COMPRESSION=none xdart   # uncompressed
```

(Detector module gaps and decompressed values are identical either way; only the
on-disk filter changes.)


## Editable install with Pixi (recommended)

On **Apple Silicon macOS, Linux x86-64, or Windows x86-64**, use the repository's
locked workspace:

```bash
git clone https://github.com/v-thampy/xdart.git
cd xdart
pixi install --locked
pixi run --locked xdart
```

`pyproject.toml` already declares `xdart = { path = ".", editable = true, ... }`
with the GUI, development, and notebook extras. Changes under `src/` are used
when you restart xdart; no separate `pip install -e` is needed. Always launch with
`pixi run --locked xdart` from this checkout to select it over a global release install.

To update an existing clone, save or commit your local work first, then run:

```bash
git pull --ff-only
git rev-parse --short=8 HEAD
pixi install --locked
pixi run --locked xdart
```

The Git hash identifies the exact source revision being tested. `--locked`
requires the lockfile to match the manifest and installs its recorded package
versions without updating the lockfile. It does not prevent editable source
changes. See the [Pixi run reference](https://pixi.sh/latest/reference/cli/pixi/run/).

The native stack comes from **conda-forge**: NumPy, h5py, hdf5plugin, HDF5,
Blosc, c-blosc2, lz4-c, Fabio, pyFAI, silx, PySide6, and xrayutilities. The local
xdart package is editable; remaining Python requirements are resolved by Pixi
through PyPI without replacing those conda packages. Inspect the environment
with `pixi list`, or confirm the source location with:

```bash
pixi run --locked python -c "import xdart; print(xdart.__file__)"
```

### Windows fresh editable install

The shared manifest and lockfile include `win-64` for Intel/AMD 64-bit Windows.
There is no platform-add or lock-generation step on a new machine. Dependency
resolution has been checked; native Windows application validation remains pending.

In PowerShell, install Git and Pixi if needed:

```powershell
winget install --id Git.Git -e --source winget
winget install --id prefix-dev.pixi -e --source winget
```

These are the official [Git](https://git-scm.com/install/windows) and
[Pixi](https://pixi.prefix.dev/latest/installation/) installation methods.
Close and reopen PowerShell so both commands are on PATH. Then clone and install:

```powershell
New-Item -ItemType Directory -Force "$env:USERPROFILE\repos" | Out-Null
Set-Location "$env:USERPROFILE\repos"
git clone https://github.com/v-thampy/xdart.git
Set-Location xdart
git rev-parse HEAD
pixi install --locked
pixi run --locked python -c "import sys, xdart; print(sys.version); print(sys.executable); print(xdart.__file__)"
pixi list
```

Expect Python 3.13, the executable under `.pixi\envs\default\python.exe`, and
xdart under this checkout's `src\xdart`. Pixi installs Python and the editable
package; a separate Python/Conda install or `pip install -e` command is unnecessary.
For VS Code/Jupyter, follow the [kernel setup](#jupyter-and-vs-code-kernel-setup) after installation.

Run these small, synthetic-data checks for native HDF5/LZ4, pyFAI, and
xrayutilities integration:

```powershell
pixi run --locked python -m pytest -q -ra --timeout=120 `
  tests/core/test_single.py::test_pyfai_q_grid_matches_detector_geometry `
  tests/core/test_nexus.py::TestResolveStackCompression::test_lz4_round_trips_when_natively_supported `
  tests/core/test_single.py::test_readonly_mask_detaches_for_pyfai_without_changing_exclusions `
  tests/core/test_circle_angles.py::test_q_identity_through_pixel_q
$LASTEXITCODE
```

Require all four tests to pass without skips and exit normally with code 0.
Then launch:

```powershell
pixi run --locked xdart
$LASTEXITCODE
```

Open representative data, process a scan, select frames, and close normally;
expect exit 0. The four checks establish basic native-library functionality,
not full application support or release readiness. Finite-save paths for
Average Scan, Stitch 1D/2D, RSM, and reintegration are implemented; their native
Windows/SMB publication and GUI behavior still require release qualification.
These install checks do not qualify those workflows.

The Windows workspace selects NumExpr's non-MKL build because pyFAI 2026.5's
direct NumExpr calls can produce invalid radial coordinates with the MKL build.
This also selects OpenBLAS for Windows; macOS/Linux lock entries are unchanged.
The conda release recipe likewise excludes MKL NumExpr builds. Close xdart and
notebook kernels, pull the correction, then run `pixi install --locked` before
restarting them. Check the backend with:

```powershell
pixi run --locked python -c "import numexpr; print(numexpr.__version__, numexpr.use_vml)"
```

Expect `2.14.2 False`. Windows performance of this dependency change remains
unmeasured.

Each new machine installs Git, Pixi, and its own local environment; the shared
Windows platform declaration and lock entries carry over with the repository.

Future dependency changes require maintainers to update the shared lockfile and
validate affected platforms. Resolving more platforms can take longer or expose
packages unavailable on Windows. Each machine installs only its platform's
packages; declaring Windows does not itself increase xdart's runtime memory or
processing cost. Dependency changes can affect performance and need their own
checks. Ordinary source edits keep using the existing editable install.

## Tests and packaging

From the repository workspace:

```bash
pixi run test                                    # headless core suite
pixi run gui-test                                # GUI suite, offscreen
pixi run python scripts/release.py check          # focused release preflight
pixi run python scripts/release.py build          # preflight, sdist/wheel, twine
```

Release preflight is a focused check; it does not replace the CI suites or native
platform testing. Publishing is performed by the release workflows when a
maintainer pushes a version tag.

To try the update offer with a development build, which has no release tag, set
`XDART_RELEASE_NOTES_FILE` to a local file in the `RELEASE_NOTES.md` format; xdart
summarizes that file instead of the tag's release notes.

## Published releases and updates

A release becomes available after the maintainer pushes its version tag **and
the package publication workflows succeed**. A commit on `main`, or a local tag,
does not update the published package. Pixi global installs use the conda channel;
the installer scripts use PyPI. If an install was pinned to an older
version, its version constraint must also be updated.

**In-app updates.** Help → Check for Updates… asks the source the install updates from
(the conda channels in a Pixi global environment's manifest, or PyPI). For a Pixi
install on macOS or Windows, xdart closes and a native progress window shows the update without opening
Terminal or a console. Its scrollable details and the `update.log` beside the installation keep the output.
Choose **Restart xdart** after successful completion; the window stays open with details on failure.
At startup and from Help, the same offer shows installed/available versions and a scrollable summary of newer
releases. **Update** starts installation; **Cancel** keeps the installed version. There is no countdown or
unattended installation. An unavailable changelog still leaves both choices and a link to the full release notes.
Linux has no progress window: there **Update** closes xdart, the update runs with nothing on screen, and xdart
reopens itself when it finishes; `update.log` keeps the output.
The helper still limits installation to 20 minutes and retains its existing cleanup protections. After an update that
did not complete, Help → Check for Updates… can retry it at once, and the next start offers it again. If the xdart
app itself does not open after a failed update on macOS, run `pixi global sync` in
Terminal. The startup offer acts only on a Pixi global environment that asks
for xdart without a version pin (as the README's install command does), or on an
installer workspace within 1.x; other setups get the command to run by hand. pip and
conda installs always get a command to copy.

Only one update can start per installation. Closing xdart before its update window is
ready cancels that attempt. xdart checks for an active updater before loading its GUI.
If an updater cannot confirm that its child processes stopped, xdart stays closed and
shows recovery instructions rather than opening a possibly half-updated environment.
