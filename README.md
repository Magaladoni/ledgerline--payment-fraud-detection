# Online Payment Fraud Detection System

**Ledgerline** is a local Streamlit application for scoring payment requests, reviewing alerts and measuring the cost of running inference. It runs immediately with a labelled synthetic fixture. A hosted notebook trains the models and exports the evidence used by the model laboratory.

This workspace runs the **balance-free XGBoost** release. Its required inputs are `step`, `type` and `amount`. Its validation-selected cutoff is **0.9573392868041992**. On the later PaySim test cohort it flagged 94 of 322 simulated frauds and 103 genuine transactions. The twelve-page dashboard includes both releases' evaluation results in **Model laboratory → Compare research releases**. [Release comparison and completion report](docs/BALANCE_FREE_RESULTS.md)

## Start on this laptop

Open PowerShell. The virtual environment, models and database are already prepared. This command checks current RAM before starting the website and avoids starting a second listener on the project port.

```powershell
Set-Location -LiteralPath 'C:\Users\mayan\OneDrive\Desktop\Online Payement Fraud detection'
$ram = [double](& .\.venv\Scripts\python.exe -I -B -c "import psutil; print(psutil.virtual_memory().percent)")
if ($ram -gt 85) {
    Write-Host "System RAM is $ram percent. Postpone startup and check again later."
} elseif ([System.Net.NetworkInformation.IPGlobalProperties]::GetIPGlobalProperties().GetActiveTcpListeners().Port -contains 8501) {
    Write-Host 'Port 8501 is occupied. Check whether Ledgerline is already running.'
} else {
    .\.venv\Scripts\python.exe -m scripts.run
}
```

Open **http://127.0.0.1:8501**. If the server is already running, open the link directly. Press Ctrl+C in the server terminal to stop a foreground launch. The launcher binds IPv4 loopback, limits numerical libraries to one thread, disables usage telemetry and directs runtime caches into the project.

## Try a complete investigation

1. Open **Executive overview** and inspect the period and category filters. The initialized balance-free ledger starts with 1,200 PaySim reference rows, two source-labelled frauds and three XGBoost flags. A fresh installation without an imported release opens with 600 generated fixture transactions. Dates reconstruct simulation hours relative to first use. Amounts are simulator currency units.
2. Open **Real-time prediction**. With the balance-free XGBoost and its default threshold, enter hour **555**, type **CASH_OUT**, amount **1235544.92**. The verified score is approximately **0.990396**, which gives **Flag**. Inspect the saved ID, timing and individual contributions.
3. Find that ID in **Investigations**, add a note and save an outcome. A flagged payment confirmed genuine becomes a false positive. The ledger retains the original score and appends case history.
4. Download the three-row template in **Batch detection**. Score it, inspect rejected rows if any, export results and optionally save valid rows. Scoring alone leaves the ledger untouched.
5. Open **Live monitoring** and start the simulated stream. Pause or stop it after observing several decisions. In **Application performance**, refresh the measurements, then compare the 32-request benchmark with ordinary interaction.

## Train in the cloud

Both completed exports are in this workspace's `data` directory. For a fresh checkout, copy your trusted `paysim-models-no-balances.zip` there before importing. The source-only distribution runs in fixture mode until import. To reproduce training later, upload `notebooks/PaySim_Cloud_Training.ipynb` to a hosted CPU runtime. KaggleHub resolves the PaySim CSV before preparation. [Cloud execution and replay](docs/CLOUD.md)

```powershell
.\.venv\Scripts\python.exe -m scripts.import_bundle data\paysim-models-no-balances.zip
```

Refresh the app. Your active version has its own transactions, alerts, settings and fixed reference sample. The importer verifies reference predictions using the pinned local libraries before activation. Only pass archives produced by your own trusted notebook. Joblib deserializes executable Python objects.

## Installation on a fresh Windows checkout

Use an existing Python 3.12 installation. Run the following from the project directory. The diagnostic commands identify the launcher and interpreter.

```powershell
py --version
py -0p
py -c "import sys; print(sys.executable)"
New-Item -ItemType Directory -Force .work\tmp | Out-Null
$env:TEMP = (Resolve-Path .work\tmp).Path
$env:TMP = $env:TEMP
py -3.12 -m venv .venv
```

If the launcher cannot see an existing standard per-user installation, the equivalent command is below. On this laptop it found Python 3.12.6.

```powershell
& "$env:LOCALAPPDATA\Programs\Python\Python312\python.exe" -m venv .venv
```

Activation is optional. If allowed by existing shell policy, use `.\.venv\Scripts\Activate.ps1`. All commands below use the interpreter directly and work without activation.

```powershell
.\.venv\Scripts\python.exe -I -m pip --isolated --disable-pip-version-check install --no-cache-dir --only-binary=:all: -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
if (Test-Path -LiteralPath data\paysim-models-no-balances.zip) {
    if (Test-Path -LiteralPath data\paysim-models.zip) {
        .\.venv\Scripts\python.exe -m scripts.import_bundle data\paysim-models.zip
        if ($LASTEXITCODE -ne 0) { throw 'Original model import failed.' }
    }
    .\.venv\Scripts\python.exe -m scripts.import_bundle data\paysim-models-no-balances.zip
    if ($LASTEXITCODE -ne 0) { throw 'Balance-free model import failed.' }
}
.\.venv\Scripts\python.exe -m scripts.init_db
```

Place both trusted archives in `data` before the import step to enable the research comparison. With just the balance-free archive, all active-model scoring features work. With neither archive, the app uses its labelled synthetic fixture. After initialization, follow [Start on this laptop](#start-on-this-laptop) from your checkout directory, substituting its path in the first line. Training and dataset acquisition take place in the hosted notebook.

## Verify, monitor and package

Before a server test, check current host RAM using the project interpreter. If utilization exceeds **85%**, postpone the live test. At 85% or below, confirm port 8501 is free and check for an existing project server before starting another instance.

```powershell
.\.venv\Scripts\python.exe -I -B -c "import psutil; print(f'Host RAM used: {psutil.virtual_memory().percent:.1f}%')"
```

```powershell
.\.venv\Scripts\python.exe -m scripts.health
.\.venv\Scripts\python.exe -m compileall -q src views scripts tests app.py
.\.venv\Scripts\python.exe -m pytest -q --basetemp=.work/pytest-tmp tests
.\.venv\Scripts\python.exe -m scripts.package
```

Pytest owns its specified temporary directory. Use a dedicated empty test path. The distribution is `outputs/ledgerline-project.zip`. It contains source, notebook, guides, tests and the CSV template. Generated models, local records, logs, virtual environments and temporary files are excluded. [The progress log](PROGRESS.md) lists commands, results and outstanding external checks.

For the live smoke check, first stop any existing Ledgerline server from its own terminal and recheck system RAM. At 85% or below, run `.\.venv\Scripts\python.exe -m scripts.smoke_server`. It starts a temporary loopback listener with an isolated database, checks HTTP health, navigates all twelve pages over WebSocket, reports the server process tree's memory use and shuts down its own server.

## Docker alternative

For an environment where Docker is already installed, use `docker compose up --build` from this folder, visit `http://127.0.0.1:8501`, then `docker compose down`. Compose publishes the service on host loopback and mounts the project's data, model and log directories. Docker image storage belongs to the Docker engine and requires separate disk budgeting. The Windows venv is the tested local path.

## Git workflow

The source package includes ignore rules for environment files, data stores, logs and generated artifacts. For a private local history, run `git init`, `git status --short`, `git add --dry-run .`, inspect the listed paths, then `git add .` and `git commit -m "Build local payment fraud monitoring workbench"`. If Git needs author details, set them with repository-local `git config user.name` and `git config user.email`. No commit or remote operation is required to run the app.

For a later, explicitly chosen GitHub upload, create an empty private repository in your account. Check `git diff --cached --stat`, set `git branch -M main`, use `git remote add origin <your-private-repository-url>`, then `git push -u origin main`. Running those commands publishes source to the selected remote. Inspect file contents and the ignore list first.

## Troubleshooting

| Symptom | Check and recovery |
|---|---|
| Python opens the Microsoft Store | Use the Python312 executable or the venv interpreter directly. |
| Activation script is blocked | Run the full venv executable path shown above. |
| Port 8501 is in use | Check the existing local page. Stop your previous server from its own terminal before restarting. |
| Model laboratory shows its setup message | Import your existing trusted Colab ZIP in the same checkout as the running app, then refresh. |
| Import reports a mismatch | Compare the dependency pins, Python minor version and feature source. Regenerate the bundle with the matching notebook. The active pointer changes only after verification. |
| Hosted dataset download fails | Attach the public dataset in Kaggle and run the notebook there. |
| Scores look identical | Check the selected model and transformed inputs. The prior baseline produces the same score for every transaction. |
| High memory use | Check host RAM and process RSS separately, stop the stream, close idle sessions and use small uploads. The app loads at most two model pairs into its process cache. |
| Database is busy | Finish the other write and retry. SQLite uses WAL and an eight-second busy timeout. Keep the live ledger on a single machine. |
| Time-filtered table is empty | Include both endpoints and one or more types. Reference timestamps are mapped simulated hours. |

## Further reading

- [Technical guide, algorithms, schema and diagrams](docs/TECHNICAL.md)
- [Interview explanations and practice questions](docs/INTERVIEW.md)
- [Cloud notebook instructions](docs/CLOUD.md)
- [Development and verification log](PROGRESS.md)

