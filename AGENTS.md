# USDCraft agent guide

This file tells a coding agent (such as Codex) working in this repository how to carry out what the
user asks: install USDCraft, generate and reconstruct assets, run the action tests, open the
viewer, and change the code. Read only the documents a task needs; the code and its tests are the
final authority.

## Rules for every task

- Run commands from the repository root with `uv run usdcraft ...`; `--help` on any command lists
  its options.
- Pass exactly the inputs and options the user gives. Do not invent a prompt, label or setting.
- Never ask for, print or write an API key. The user puts it in `.env` themselves.
- Never create or edit a record by hand; records are written only by the commands below.
- Do not install system packages, run remote install scripts or accept a license for the user.
  List what the user has to run and stop.
- After a run, report the printed `record_id`, any warnings and how to open it in the viewer. A run
  that ends with `status=blocked` (exit code 3) means the agent declined the request: report its
  `blocked_reason` as the outcome and do not retry it.

## Install USDCraft

Check the prerequisites first: macOS or Linux, [`uv`](https://docs.astral.sh/uv/), and Node.js
^20.19 or >=22.12 with npm. If one is missing, report it with its install link and stop. Otherwise:

```bash
uv sync
uv run usdcraft setup
```

On Ubuntu, if Chromium reports missing system libraries, tell the user to run
`uv run playwright install-deps chromium` (it needs administrator rights). Finish by saying that
the Codex workflows are ready, and that the API workflows need `OPENAI_API_KEY` in `.env` (copied
from `.env.example`).

## Set up the action tests

The action tests (`usdcraft eval`) and the viewer's simulations need an NVIDIA GPU and a separate
Python environment with **Isaac Sim 6.2.0 and Isaac Lab 44.0.1**. By default it lives in
`usdcraft-isaac-env/` in the repository root (ignored by git), where USDCraft finds it without
further configuration.

1. **Check the machine.** Run `nvidia-smi`. If there is no NVIDIA GPU or driver, or the GPU, driver
   or operating system does not meet the
   [Isaac Sim requirements](https://docs.isaacsim.omniverse.nvidia.com/latest/installation/requirements.html),
   report that and stop. In practice this means Linux with an NVIDIA GPU (the setup below is verified
   on Linux x86_64). Installing also needs `git` (some packages come from git repositories), `cmake`
   and a C/C++ compiler (one package is built from source), and about 30 GB of disk; if one is
   missing, tell the user what to install.
2. **Use an existing environment** if the user has one: check it with
   `<python> -c "import isaacsim, isaaclab, isaaclab_physx"` and have the user set
   `export USDCRAFT_ENGINE_PYTHON=<python>` in their shell profile. Then go to step 5.
3. **Otherwise install the default one.** Isaac Lab 44.0.1 is the
   [Isaac Lab](https://github.com/isaac-sim/IsaacLab) `main` branch at commit `bb4d991`; its lock
   file pins Isaac Sim 6.2.0. From the repository root:

   ```bash
   git clone https://github.com/isaac-sim/IsaacLab.git usdcraft-isaac-env/IsaacLab
   git -C usdcraft-isaac-env/IsaacLab checkout bb4d9915f48e0529b6fc5c2982629aed0891b574
   cd usdcraft-isaac-env/IsaacLab
   UV_PROJECT_ENVIRONMENT=../venv uv sync --frozen --extra isaacsim
   cd ../..
   uv pip install --python usdcraft-isaac-env/venv/bin/python imageio-ffmpeg==0.6.0   # test videos
   ```

   This downloads several GB; the python is `usdcraft-isaac-env/venv/bin/python`.
4. **Accept the Isaac Sim license.** The first start asks for it. The user runs, in their own
   terminal, `usdcraft-isaac-env/venv/bin/python -c "import isaacsim"` and answers the prompt; do
   not accept it for them.
5. **Verify.** Compile an SDK example and drop it:

   ```bash
   mkdir -p /tmp/usdcraft-check
   # copy the python block of sdk/_examples/base/dynamic_volume_stress_ball.md to /tmp/usdcraft-check/model.py
   uv run usdcraft compile /tmp/usdcraft-check/model.py --output /tmp/usdcraft-check/out --no-render
   uv run usdcraft eval --usd /tmp/usdcraft-check/out/isaac/asset.usda --probe drop --video none \
     --output /tmp/usdcraft-check/eval
   ```

   The setup works when `/tmp/usdcraft-check/eval/summary.csv` shows `status` `completed` and
   `env_ok` `True`. `env_ok` `False` means the engine versions differ from those above: the tests
   still run, but say so when reporting results.

## Generate an asset

Inputs: text, one reference image (`--image`), or both.

- **Via the API** (needs `OPENAI_API_KEY`): `usdcraft generation "<request>" [--image PATH]`
  starts right away. `generation-batch <csv>` runs a CSV (columns:
  [`usdcraft/generation/README.md`](usdcraft/generation/README.md#generation-csv)).
- **Via Codex** (no API key, no time limit): `usdcraft generation-codex`, using the confirmation
  steps below. When the user asks to start directly, add `--direct` instead.
  `generation-codex-batch <csv>` runs a CSV directly.

Inside Codex, the Codex commands use the conversation's model and reasoning effort; otherwise, or
when the user names others, pass `--model` and `--reasoning` together.

## Reconstruct an object

Inputs: a source mesh and `--image` with a photo of the same object; optionally `--prompt`,
`--guidance`, `--label`, the source frame (`--up-axis`, `--front-axis`, `--meters-per-unit`),
`--mesh-cleanup` and `--photo-evidence`, only when the user gives them.

- **Via the API:** `usdcraft reconstruction <mesh> --image <photo>`; `reconstruction-batch <csv>`
  for a CSV (columns:
  [`usdcraft/reconstruction/README.md`](usdcraft/reconstruction/README.md#reconstruction-csv)).
- **Via Codex:** `usdcraft reconstruction-codex`, with the confirmation steps below or `--direct`;
  `reconstruction-codex-batch <csv>` for a CSV.
- **Via GitHub Copilot CLI:** `usdcraft reconstruction-copilot` requires an authenticated Copilot
  CLI, plus explicit `--model` and `--reasoning`. It uses the CLI's OS sandbox for shell commands;
  on Linux, first check its required host/container prerequisites with `copilot help sandbox`.
  The sandbox must be configured to grant the checked-out USDCraft source root read-only access
  (`sandbox.userPolicy.filesystem.readonlyPaths`) so its CLI can import the project code. Do not
  grant that checkout read/write access; remove credentials from it or explicitly deny their paths
  before granting read access. The run workspace is the only project path that needs writes.
  Each run uses the Copilot CLI's minimum 30-credit cap.
  This first version refuses `--mesh-cleanup` and `--image-observation`; if scale estimation would
  otherwise run, pass `--meters-per-unit`. It does not fall back to Codex or the API and has no
  batch command.

## Confirming a Codex run

Unless the user asked to start directly:

1. Run the command without `--confirm-generation` / `--confirm-reconstruction`. This only checks
   the inputs and prints a summary and a fingerprint; it starts nothing.
2. Show the user the summary once (the request, inputs, model, reasoning effort and fingerprint),
   ask them to approve or cancel, and end the turn.
3. After the user approves in a later message, rerun the same command with
   `--confirm-generation <fingerprint>` (or `--confirm-reconstruction <fingerprint>`). If any
   input changed, check again first.

Never add `--direct` only to skip a confirmation the user has not given.

## Run the action tests

```bash
uv run usdcraft eval --record <record_id>                # drop, pick and the asset's own tests
uv run usdcraft eval --record <record_id> --probe fold   # chosen tests only
```

To find a record, for example "my latest asset", list `data/records/` and take the record whose
`record.json` has the newest `created_at`. Results go to `data/cache/record_evals/<record_id>/<time>/`,
and the viewer's Simulation tab replays them. Report from `summary.csv`: per test,
`status`, the rule in `problem` (a failure) or `flag` (a warning), and `env_ok`. The tests and rules
are described in [`usdcraft/simulation/README.md`](usdcraft/simulation/README.md). If the command
reports no Isaac Sim environment, go through [Set up the action tests](#set-up-the-action-tests).

## Other tasks

| The user asks to | Run |
| --- | --- |
| Open the viewer | `uv run usdcraft viewer` (http://127.0.0.1:8770); it runs simulations when the Isaac Sim environment is set up; `--read-only --host 0.0.0.0` shares a review copy |
| Check or compile a `model.py` | `uv run usdcraft check <model.py>`, `uv run usdcraft compile <model.py> --output <dir>` |
| Rebuild a record's exported files | `uv run usdcraft rematerialize <record_id>` |
| Write training annotations | `uv run usdcraft training-annotate <record_id>` |
| Check stored records | `uv run usdcraft generation-validate --all`, `uv run usdcraft reconstruction-validate --all` |

Where results are stored: [`data/README.md`](data/README.md).

## Changing the code

Read [`CONTRIBUTING.md`](CONTRIBUTING.md) for the checks a change must pass and
[`docs/architecture.md`](docs/architecture.md) for the rules that span components, then the
document of the component you change:

| Component | Document | Code |
| --- | --- | --- |
| Command line | `README.md` | `usdcraft/cli.py` |
| Shared agent pipeline and its rules | `usdcraft/pipeline/README.md` | `usdcraft/pipeline/` |
| Generation | `usdcraft/generation/README.md` | `usdcraft/generation/` |
| Reconstruction | `usdcraft/reconstruction/README.md` | `usdcraft/reconstruction/` |
| API-key runs and batches | `usdcraft/pipeline/provider/README.md` | `usdcraft/pipeline/provider/`, `usdcraft/pipeline/batch.py` |
| SDK used in `model.py` | `sdk/README.md`, then the relevant `sdk/_docs/` | `sdk/_core/`, `sdk/_profiles.py` |
| Check, compile and export | `usdcraft/compile/README.md` | `usdcraft/compile/` |
| Records | `storage/README.md` | `storage/` |
| Action tests | `usdcraft/simulation/README.md` | `usdcraft/simulation/eval/` |
| Training annotations | `usdcraft/training/README.md` | `usdcraft/training/` |
| Viewer | `viewer/README.md` | `viewer/api/`, `viewer/web/src/` |

`sdk/_docs/` and `sdk/_examples/` are what the asset-writing agent reads: keep repository, storage
and viewer instructions out of them, and update `sdk/_profiles.py` when adding or removing one.
Update the document of any component whose behavior you change.
