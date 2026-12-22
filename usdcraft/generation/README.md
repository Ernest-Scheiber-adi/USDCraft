# Generation

Generation creates a new asset from a text request, a reference image, or both. An agent writes
the asset as a `model.py` with the USDCraft SDK, checks and repairs it, and the result is exported
and stored as a record under `data/records/`.

## Inputs

- **Text only:** the request names the object and what it must do.
- **Image only:** the agent rebuilds the object shown as a complete, usable asset.
- **Text and image:** the image shows the object; the text adds to or overrides what it shows.

The image is a reference, not ground truth: the agent completes what it does not show.

## Running with an API key

```bash
uv run usdcraft generation "a desk lamp with a weighted base and a hinged arm"
uv run usdcraft generation --image lamp.jpg "a desk lamp"
uv run usdcraft generation-batch rows.csv --concurrency 4
```

| Option | Use |
| --- | --- |
| `--image PATH` | Reference image |
| `--label NAME` | Display name of the record |
| `--model`, `--reasoning` | Model and reasoning effort (default from `.env`) |
| `--api-style responses\|chat-completions` | API style of the endpoint (default `responses`) |
| `--timeout SECONDS` | Deadline of each model request (default 900) |
| `--image-observation` | Describe the image in a separate step before the agent starts |
| `--keep-workspace` | Keep the working folder of a successful run |
| `--json` | Print one JSON object |

The endpoint and key come from `.env`; see [`.env.example`](../../.env.example).

## Running with Codex

`generation-codex` runs the same agent on your Codex account (no API key, no time limit). It first
prints a summary and a fingerprint; run it again with `--confirm-generation <fingerprint>` to start,
or pass `--direct` to start right away.

```bash
uv run usdcraft generation-codex "a desk lamp" --model <model> --reasoning <effort> --direct
uv run usdcraft generation-codex-batch rows.csv --model <model> --reasoning <effort> --concurrency 4
```

Without `--model` and `--reasoning`, a run started inside Codex uses the conversation's model. The
`codex` executable must be on `PATH` or named by `USDCRAFT_CODEX_BIN`.

### Generation CSV

`generation-batch` and `generation-codex-batch` read one request per row:

| Column | Required | Meaning |
| --- | --- | --- |
| `row_id` | yes | Unique row identifier |
| `prompt` | yes (may be empty) | Request text |
| `image_path` | yes (may be empty) | Reference image, relative to the CSV |
| `label` | no | Display name |
| `image_observation` | no | `true` or `false` (default `false`) |
| `model`, `reasoning` | no | Per-row model and reasoning effort, both or neither |
| `api_style` | no | Per-row API style (API key runs only) |

`--validate-only` checks the CSV without running it. With an API key each row may take up to 32
minutes (`--run-timeout SECONDS`, `0` for no limit); a timed-out row keeps its working folder.

## Running with Claude Code

`generation-claude` runs the same Author through the Claude Code CLI, on your Claude Code sign-in
(no API key). It prints the same summary and fingerprint first; confirm with
`--confirm-generation <fingerprint>` or start with `--direct`.

```bash
uv run usdcraft generation-claude "a desk lamp" --model sonnet --reasoning medium --direct
uv run usdcraft generation-claude --image photo.jpg --model sonnet --reasoning medium --direct
```

- **Required options:** `--model` (a Claude Code model name or alias) and `--reasoning` (`low`,
  `medium`, `high`, `xhigh` or `max`). There is no Codex session to inherit them from.
- **Not supported yet:** `--image-observation` and a batch command. Neither falls back to Codex or
  the API.
- **Everything else** (prerequisites, confinement to the workspace, how images reach the Author,
  the `claude-cli` record identity and its `claude_*` trace files) is as described for
  [`reconstruction-claude`](../reconstruction/README.md#running-with-claude-code).

## Results

A successful run prints the new `record_id`; the record holds the `model.py`, its inputs and the
exported asset, and opens in the viewer. A failed run keeps its working folder under `data/local/`.
When the agent cannot build a usable asset it stops with `status: blocked` (exit code 3) and the
reason, and creates no record.

## Source map

- [`prompt.py`](prompt.py): the agent's task.
- [`command.py`](command.py), [`provider_command.py`](provider_command.py): the Codex and API runs.
- [`provider_batch.py`](provider_batch.py), [`codex_batch.py`](codex_batch.py): batches.
- [`persist.py`](persist.py): storing the record.
