# AntAIgent

AntAIgent answers questions about a folder of code or data. You point it at a folder, it
reads and indexes the files once ("learning"), and then you ask questions in plain English.
Answers cite the files and lines they come from, such as `src/report.py:40-62`. It can also
write new files from what it learned, such as a script, a notebook, or an Excel input laid
out like one of the project's files.

Everything runs on your own PC. The AI models run locally, in
[llama.cpp](https://github.com/ggml-org/llama.cpp) or [Ollama](https://ollama.com), and the
index is a SQLite file under `~/.antai`. Your files and questions never leave the machine.

**What you need:**

- Windows with PowerShell. macOS and Linux work too: see the note in [step 2](#2-turn-on-the-environment).
- An NVIDIA GPU with 16 GB of memory is best. Without one it works, but slowly.
- About 15 GB of free disk space for the models.
- [uv](https://docs.astral.sh/uv/getting-started/installation/), which installs Python and
  AntAIgent's libraries.

## Contents

- [Quick start](#quick-start)
  1. [Install AntAIgent](#1-install-antaigent)
  2. [Turn on the environment](#2-turn-on-the-environment)
  3. [Choose where the models run](#3-choose-where-the-models-run)
  4. [Finish setup and check it](#4-finish-setup-and-check-it)
  5. [Learn a folder and ask a question](#5-learn-a-folder-and-ask-a-question)
- [Everyday use](#everyday-use): [writing files](#writing-files),
  [questions about AntAIgent itself](#questions-about-antaigent-itself)
- [Troubleshooting](#troubleshooting)
- [The desktop app](#the-desktop-app)
- [What gets learned](#what-gets-learned): [skipped files](#skipped-files),
  [data files](#data-files), [PDFs](#pdfs), [summaries](#summaries)
- [Where the models run](#where-the-models-run): [llama.cpp](#llamacpp),
  [Ollama](#ollama), [without an embedding model](#without-an-embedding-model)
- [Settings](#settings)
- [How it works](#how-it-works)
- [Project layout](#project-layout)
- [Development](#development)
- [Roadmap](#roadmap)

## Quick start

Steps 1 to 4 are done once. After that, see [Everyday use](#everyday-use).

### 1. Install AntAIgent

Open a PowerShell terminal in the AntAIgent folder. In VS Code: **Terminal → New Terminal**,
and pick the AntAIgent folder if it asks. Then run:

```powershell
uv venv --python 3.12
uv pip install -e ".[gui]"
```

This creates a private Python environment in the `.venv` folder and installs AntAIgent and
its libraries there. Nothing is installed system-wide. Leave out `[gui]` if you don't want the
desktop app.

**Run `uv venv` only the first time.** If the AntAIgent folder already has a `.venv` folder,
skip to step 2. Running `uv venv` again deletes the environment to replace it. While VS Code
is using the environment, that stops halfway with *Access is denied* and leaves it broken.
To install updates later, `uv pip install -e ".[gui]"` on its own is enough.

### 2. Turn on the environment

The `antai` command is inside `.venv\Scripts`, so PowerShell only finds it once the
environment is turned on ("activated"). From the AntAIgent folder, run:

```powershell
.venv\Scripts\Activate.ps1
```

**It worked if your prompt now starts with `(.venv)`**, like this:

```
(.venv) PS C:\Users\you\Desktop\AntAIgent>
```

It stays on until you close that terminal. **Every new terminal needs it again**, unless you
do one of these:

- **Let VS Code do it (recommended).** Press Ctrl+Shift+P, run **Python: Select
  Interpreter**, choose the AntAIgent folder if it asks, and pick the entry marked `.venv`.
  Then close the terminal and open a new one. From now on, every new terminal in the
  AntAIgent folder starts with `(.venv)`.
- **Skip activation** and type the full path each time, from the AntAIgent folder:
  `.venv\Scripts\antai ask "..."`.

If PowerShell says *running scripts is disabled on this system*, first run
`Set-ExecutionPolicy -Scope Process RemoteSigned`. It only affects that one terminal.

On macOS or Linux, activate with `source .venv/bin/activate`. Everything else is the same.

All the commands from here on assume your prompt starts with `(.venv)`.

### 3. Choose where the models run

AntAIgent uses two models: `gpt-oss-20b` writes the answers (13.8 GB) and
`nomic-embed-text` finds the relevant files (0.3 GB). Pick **one** way to run them.

**A. llama.cpp** (the default). It doesn't need the Ollama app. `antai setup` in the next
step downloads llama.cpp and copies the two model files into place. It copies them from one
of two places:

- **Ollama's model store**, if Ollama is or was installed on this PC with those models.
  Nothing to do here.
- **A folder you name**, otherwise. Get the two files (`gpt-oss-20b.gguf` and
  `nomic-embed-text.gguf`) from someone who has them: they're in `~/.antai/models` on any PC
  that ran this setup. Put them in a folder, such as a network share or a USB drive, and run
  this once:

  ```powershell
  setx ANTAI_MODEL_SOURCE "\\server\share\antai-models"
  ```

**B. Ollama**. Install the [Ollama app](https://ollama.com/download), then run:

```powershell
ollama pull gpt-oss:20b
ollama pull nomic-embed-text
setx ANTAI_BACKEND ollama
```

After any `setx`, **close and reopen VS Code** (all of it, not just the terminal), or open a
new PowerShell window. Programs only see a `setx` setting once they restart.

### 4. Finish setup and check it

```powershell
antai setup
antai doctor
```

- `antai setup` downloads the code parsers. With llama.cpp, it also downloads llama.cpp and
  copies the two model files. It needs internet. Running it again is safe, because it skips
  whatever is already there.
- `antai doctor` checks everything and prints one line per check. Lines starting with `OK`
  or `--` are fine. A `WARN` or `FAIL` line says what's wrong.

### 5. Learn a folder and ask a question

```powershell
antai learn C:\path\to\project
antai ask "How does the reporter build its summary?"
```

`learn` reads the whole folder the first time. Later runs only process files that changed.
The first question takes about 20 seconds, because the models have to load. They then stay
loaded for 30 minutes, so later questions are quicker.

To use the desktop app instead, run `antai gui`.

## Everyday use

1. Open a terminal and check that the prompt starts with `(.venv)`. If not, see
   [step 2](#2-turn-on-the-environment).
2. If the project's files changed, run `antai learn <folder>` again. `antai watch` keeps the
   index up to date while you work.
3. Ask with `antai ask "..."`, or use `antai gui`.

Once the environment is on, `antai` works from any folder, not just the AntAIgent one.

| Command | What it does |
|---|---|
| `antai learn <folder>` | Index a folder. Run it again any time: only changes are processed. |
| `antai ask "<question>"` | Answer a question about the project, with citations. |
| `antai write <file> "<what>"` | Write a new file from what was learned: a script, notebook, Excel input and so on ([more](#writing-files)). |
| `antai gui` | Open the [desktop app](#the-desktop-app). |
| `antai summarize` | Write file, folder and project summaries, which help with broad questions ([more](#summaries)). |
| `antai search "<words>"` | Show what the search finds, without asking the model. |
| `antai symbol <name>` | Where a function or class is defined, what calls it, and what it calls. |
| `antai deps <file>` | What a file imports, and which files import it. |
| `antai overview` | The project overview and the top-level folder summaries. |
| `antai watch` | Re-learn automatically while you work. Ctrl+C stops it. |
| `antai status` | What's indexed, and what was skipped and why. |
| `antai projects` | Every folder you've learned. |
| `antai doctor` | Check the models, GPU use, AntAIgent's own files and optional extras. |
| `antai setup` | One-time downloads (see [step 4](#4-finish-setup-and-check-it)). |

Commands work on the learned project that contains your current folder, or else on the one
you used most recently. Add `-p <folder>` to choose one.

Useful `ask` options:

- `--think low` or `--think medium` for quicker answers to simple questions. The default is
  `high`.
- `--show-thinking` to see the model's reasoning.
- `-k 20` to give the model more excerpts.
- `-m <model>` to use a different chat model.

### Writing files

Ask for a file and AntAIgent makes it from what it learned: a script or notebook that uses the
project's code, or an input spreadsheet like one the project has. In the app, just ask in the
**Ask** tab, in a sentence:

- *make me a test excel input for project 3*
- *an input like the project 2 one, but just for the Ontario stands*
- *can you write a notebook that plots the yield curves*

AntAIgent works out whether you want an answer or a file. For a file, it:

1. Chooses a name, the format, and which of the project's files to follow.
2. Reads those files, and writes a short description of what the new file will contain. If it
   has misunderstood you, this is where you'll see it: press **Stop** and say what you meant.
3. Writes the file and checks it. If a check finds a problem, the model gets one chance to put
   it right. Whatever still looks wrong is shown as **Check**.
4. Shows you the file, with a **Save...** button. In a workbook, what the model changed is
   marked, and new rows are written out in full. Nothing is saved until you click and choose
   where. **Show in folder** then shows it in Explorer, without opening it.

A saved file isn't learned by itself, so look it over first. Press **Update** when you want it in
the **Files** list and in answers. AntAIgent remembers which files it made: it doesn't take them
as examples of how your project does things, unless you name one.

Follow up to change it: *make it run to 2100 instead*, then *and add a wildfire in 2050*. Each
change builds on the file as it is now. Files are kept with the chat, so you can save one later.

**If a file doesn't work**, say what happens, or paste the error: *it fails with KeyError:
'age'*. This works in any chat and for any file in the project, if you name it: *fix
plot_yields.ipynb, the second cell fails*. AntAIgent starts from the file on your disk, so your
own edits are kept, and it can see the errors saved in a notebook. **Save...** then offers the
same place, and the file there is only replaced if you say so. To hear what is wrong without
getting a new version, ask a question instead: *why does it fail?*

**If a file isn't laid out like yours**, say so: *follow the same format as the other input
files*. AntAIgent then makes it again from one of them, instead of changing the one it got wrong.
It follows the file you name (*like run 8.1*). If you don't name one, it picks the most typical:
for a workbook, one with the sheets that most of the project's workbooks have. The line under the
file's name says which it copied, as in *copy of run2_1_input.xlsx*. A notebook for a workbook
follows the notebook that goes with the copied one.

From the terminal, `antai write` does the same for a file you name, and saves it straight away:

```powershell
antai write ontario_input.xlsx "like the project 2 input, but just the Ontario stands"
antai write plot_yields.ipynb "plot the yield curves"
antai write run_scenario.py "run scenario 10 with the sample growth curves"
```

It takes the same `-p`, `-k`, `-m` and `--think` options as `ask`. An existing file is only
replaced if you add `--overwrite`.

| Format | What you get |
|---|---|
| `.py`, `.sql`, `.ps1`, `.md`, `.json`, `.yaml`, `.csv` and other text files | The file as the model writes it. Python and JSON are checked for syntax errors, and CSV for the same number of values on every row. |
| `.ipynb` | A Jupyter notebook. The model writes a Python script with `# %%` cell markers, and AntAIgent turns that into the notebook. Each code cell is checked for syntax errors. |
| `.xlsx` | An Excel workbook: a copy of one the project has, with changes (see below), or a new one with a bold, frozen header row. What the model writes is stored as values, never formulas. |

Formats that aren't text, such as `.docx`, `.pdf` and `.parquet`, can't be written.

**An Excel file like one you have.** The new workbook starts as an exact copy of yours, so its
sheets, columns and formatting stay as they were. The model only says what to change: which
rows to keep ("where `admin_boundary` is Ontario"), which values to set, and which rows to add.
It never retypes rows that are already there, so they can't be altered by accident. AntAIgent
then keeps the rest of the workbook in line, and lists what it did:

- Columns that number the rows are numbered from the top again.
- A table on another sheet with one numbered row for each of the rows loses or gains the same
  ones.
- A setting that counts them, such as `nrows`, gets the new number.
- Rows that the remaining ones are looked up in, such as each stand's yield curve, are kept. So
  are settings that all of the project's workbooks of that kind have, such as `simulation_start`.
- A map of cells (`nrows` by `ncols`) that says which row applies where keeps its size.

If the project has at least three workbooks of a kind, AntAIgent also reads which words they use in
each column, such as the disturbance types, and tells the model to choose from them.

What it can't settle is shown as **Check**:

- A name that none of those workbooks use, or values that none of them have in one row.
- A workbook that isn't laid out like any of the project's.
- Rows left out although they hold what you asked for.
- A new row that leaves gaps, or that nothing in the workbook points to.
- A count that no longer adds up.

No **Check** doesn't mean that the file works: AntAIgent doesn't know the rules of the program
that reads it, so run it before you rely on it.
Pictures and some charts can't be copied, and the notes say so when any are lost. To choose the
workbook yourself, name it in your message, or use `--like path\to\workbook.xlsx` with
`antai write`.

**Good to know:**

- **Read the file through before you use it.** The model can still get things wrong, and
  AntAIgent never runs what it makes. The notes under the file say what was assumed.
- **It takes about half a minute**, or up to three when a check sends it back. Files are written
  at medium reasoning effort (`ANTAI_WRITE_THINK`), even if answers use `high`: at high, gpt-oss
  tends to reason until the context window is full and never starts the file. If it says it
  *ran out of room*, ask for something smaller, or raise `ANTAI_NUM_CTX`.
- **Long files can't be changed here.** The model writes the whole file again, so the limit is
  16,000 characters. For a longer one, ask what to change and edit it yourself.
- **New tables should be small.** The model writes every new row itself, so ask for tens of
  rows, not thousands. For more, ask for a script that makes the file.

### Questions about AntAIgent itself

AntAIgent knows its own README and code. Whichever project you're in, you can ask it how to
set it up, use it or change its settings:

```powershell
antai ask "How do I make antai skip a folder?"
antai ask "What does ANTAI_TOP_K do?"
```

A question is about AntAIgent when it names it: `antai`, `AntAIgent`, an `ANTAI_` setting or
`.antaiignore`. In the app, so is a short follow-up to such a question. AntAIgent then adds
excerpts of its own files to the project's, and cites them as `AntAIgent/<path>`, such as
`AntAIgent/README.md:388-412`. In the app, those citations open in the File tab like any
other.

There's nothing to set up. The first question about AntAIgent learns its README,
`pyproject.toml` and `src` folder, which takes a few seconds. Later questions only relearn
what changed, so answers keep up with the code. The tests are left out, because their
made-up projects and settings would pass for AntAIgent's own.

This index is kept apart from your projects, in `itself.db` under `~/.antai/projects`.
`antai projects` doesn't list it, and it never changes an index you built with
`antai learn` for the AntAIgent folder. When the project you're asking about *is* the
AntAIgent folder, nothing is added, because the project's index has the files already.
`antai doctor` shows how many of its own files AntAIgent has learned.

## Troubleshooting

**`antai : The term 'antai' is not recognized`**
The environment isn't on in this terminal. From the AntAIgent folder, run
`.venv\Scripts\Activate.ps1` ([step 2](#2-turn-on-the-environment)). Typing `activate` or
`.venv` on its own doesn't work. Neither does `setup` on its own: that runs an unrelated
PowerShell command. It's always `antai setup`.

**`.venv\Scripts\Activate.ps1 : The module '.venv' could not be loaded`**
PowerShell can't find that file. First check that you're in the AntAIgent folder:
`cd C:\path\to\AntAIgent`. If you are, the environment is missing its activate script.
That usually means `uv venv` was run again and stopped halfway. Repair it as described in the
next problem.

**`uv venv` says `failed to remove directory ...\.venv\Scripts: Access is denied`**
Something is still running from the environment, usually VS Code: its Python extensions
(such as the Black formatter) run `.venv\Scripts\python.exe`, and Windows won't delete a
program that's running. uv deleted part of the environment before it stopped, so AntAIgent
and the activate script are gone.

**Don't run `uv venv` again: while VS Code is open, it fails the same way.** Repair the
environment in place instead. This works with VS Code open. From the AntAIgent folder:

```powershell
uv pip install -e ".[gui]"
uv venv --clear --python 3.12 $env:TEMP\antai-scripts
Copy-Item $env:TEMP\antai-scripts\Scripts\activate.ps1 .venv\Scripts\
```

The first line puts AntAIgent and its libraries back. The other two make a throwaway
environment in your temp folder and copy its activate script, which works in any folder.
Then run `.venv\Scripts\Activate.ps1` and `antai doctor` to check.

If you'd rather start from a completely fresh environment, close VS Code (and the AntAIgent
app) first. Then run `uv venv --clear --python 3.12` and `uv pip install -e ".[gui]"` from a
PowerShell window opened from the Start menu.

Either way, your indexes, chats and model files are safe. They're stored in `~/.antai`, not
in `.venv`.

**`running scripts is disabled on this system`**
Run `Set-ExecutionPolicy -Scope Process RemoteSigned`, then activate again.

**New VS Code terminals don't start with `(.venv)`**
VS Code is using a different Python for the AntAIgent folder. Run **Python: Select
Interpreter**, pick `.venv`, and open a *new* terminal. Terminals that are already open
don't change.

**`python` starts the wrong version**
Without activation, `python` is whatever Python is installed system-wide. Activate first, or
run `.venv\Scripts\python`.

**`antai doctor` shows the wrong backend after `setx ANTAI_BACKEND ...`**
The terminal started before the setting existed. Close and reopen VS Code, or open a new
PowerShell window. To switch only the current terminal, run `$env:ANTAI_BACKEND = "ollama"`
(or `"llamacpp"`).

**An answer takes a long time to start**
After 30 minutes without questions, the models are unloaded to free the GPU. The next
question loads them again, which takes about 10 to 20 seconds.

## The desktop app

`antai gui` opens a native window (Qt). On Windows, `antai-gui` starts it without a console
window, so you can pin it to the taskbar. It has:

- **Ask**: a chat about the project. Answers stream in as formatted Markdown, follow-up
  questions remember the conversation, and every `path:start-end` citation is a link that
  opens the file at those lines. It also [makes and fixes files](#writing-files) when you ask.
- **Search**: hybrid search results with a preview of each excerpt.
- **File**: the source with syntax colouring and the cited lines highlighted, next to the
  file's summary, outline, imports and the files that import it.
- **Symbol**: where a function or class is defined, every call site, and what it calls.
- **Overview**: the project overview, index statistics, folder summaries and skipped files.
- A sidebar with the file tree, a symbol finder, and **Chats**: every conversation is saved
  per project, so you can reopen one and carry on where you left off. Right-click a chat to
  rename or delete it.
- Toolbar buttons to learn a new folder, update the index, summarize, or watch for changes.

Chats are stored in `chats.db` next to the project's index, not inside it, so rebuilding
the index (`learn --full`, or changing the embedding model) never deletes them.

## What gets learned

### Skipped files

`.gitignore` files are honoured at every level, and common noise is skipped by default
(`.git`, `node_modules`, virtual environments, build output, lock files, binaries, images,
Office documents, file geodatabases). HTML pages produced by API documentation generators
(pdoc, Sphinx, Doxygen, Javadoc, TypeDoc and others) are skipped too, because they repeat the
source code that is already indexed.

Common secret files are never learned, because the index keeps a copy of everything it reads
and answers can quote it: `.env` and `.env.*` (but not `.env.example`, `.env.sample` or
`.env.template`), private keys and certificates (`*.pem`, `*.key`, `*.p12`, `*.pfx`,
`id_rsa` and friends), and `.netrc`, `.pypirc` and `.npmrc`. Symlinks and junctions that
point outside the folder are not followed, so learning never reads files from elsewhere.

To skip anything else, add a `.antaiignore` file with gitignore syntax, for example:

```
archive/
*.log
```

`antai status` lists every skipped file and the reason.

### Data files

CSV, TSV, Parquet and Excel files are profiled instead of read as text: row counts, each
column's type, value range, mean, most common values and how often it's empty, plus a few
sample rows (one profile per Excel sheet). SQLite databases and GeoPackages get a description
of each table's columns. That lets `ask` answer questions like "which file has the biomass
column?" or "what are the possible values of status?". Profiling uses DuckDB and runs
locally. Files over 200 MB are profiled from a 500,000-row sample.

### PDFs

PDFs up to 2,000 KB are read page by page (with pypdf, locally), along with any values
filled into their form fields, so answers can cite the pages they use, such as
`report.pdf:3-4`. Scanned pages are pictures, not text, so a scanned PDF is listed as
skipped until it has been through OCR. Password-protected PDFs are skipped too. PDFs that
were skipped before this was added are read on the next `learn`.

### Summaries

`antai summarize` (or **Summarize** in the app) has the chat model write a short summary of
every file, then every folder, then an overview of the whole project. `ask` uses them for
broad questions such as "what does this project do?" or "where is validation handled?",
which no single excerpt answers. The first run takes a few seconds per file. After that,
only files that changed since their summary, and the folders above them, are redone.

## Where the models run

`ANTAI_BACKEND` chooses: `llamacpp` (the default) or `ollama`. Both use the same model files,
so answers and search are the same, and an index built with one works with the other without
relearning.

### llama.cpp

The default. AntAIgent starts llama.cpp's `llama-server` itself, so it doesn't need the
Ollama app and also works on PCs where that isn't allowed.

`antai setup` gets everything without Hugging Face or the Ollama app:

- **llama.cpp** comes from its official GitHub releases: the newest build that has been out
  for a day, the CUDA version for NVIDIA GPUs (about 750 MB) and Vulkan otherwise. Each file
  is checked against the SHA-256 GitHub publishes. It goes in `~/.antai/llama.cpp`. To use
  a copy IT installed instead, set `ANTAI_LLAMA_SERVER` to its `llama-server.exe`.
- **The models** (`gpt-oss-20b.gguf`, 13.8 GB, and `nomic-embed-text.gguf`, 0.3 GB) are
  copied into `~/.antai/models` from one of two places:
  - Ollama's model store, if Ollama is or was installed on this PC.
  - The folder named in `ANTAI_MODEL_SOURCE`, such as a network share or a USB drive
    holding the two files. They can be copied from `~/.antai/models` on a PC that already
    has them.

  Either way, they're checked against the SHA-256 sums AntAIgent records for them. GitHub
  can't host them, because it limits files to 2 GB.
- **gpt-oss's chat template**, which Ollama's file doesn't include, ships with AntAIgent
  (`llm/templates/gpt-oss.jinja`, from the gpt-oss release, Apache-2.0).

**Removing Ollama afterwards.** Once `antai setup` has copied the models, Ollama isn't
needed. You can uninstall it, and AntAIgent never contacts it while it uses llama.cpp.
Existing indexes keep working. After that, `~/.antai/models` holds the only copy
of the model files on the PC, and `antai setup` can't copy them again. So first keep a copy of
the two `.gguf` files somewhere else, such as a network share or a USB drive. You can then
restore them with `ANTAI_MODEL_SOURCE`.

How it runs:

- One `llama-server` per model, listening only on 127.0.0.1, with a random access key
  (`~/.antai/llama.cpp/api-key.txt`) so other programs can't use it, and `--offline` so it
  never uses the network.
- The servers keep running between commands, so a question doesn't wait for the 13 GB model
  to load again. After `ANTAI_KEEP_ALIVE` (30 minutes) without requests they free the GPU,
  and the next question loads the model again (about 10 s). Their logs are in
  `~/.antai/llama.cpp/logs`.

Check with IT that llama.cpp itself is allowed. If Ollama is blocked because local AI isn't
allowed, llama.cpp falls under the same rule.

### Ollama

Set `ANTAI_BACKEND` to `ollama` to use the Ollama app instead (see
[step 3](#3-choose-where-the-models-run)). AntAIgent talks to it at `http://127.0.0.1:11434`,
using the models `gpt-oss:20b` and `nomic-embed-text`. `ANTAI_OLLAMA_URL` points it
elsewhere, but that sends your files and questions to that machine, and `antai doctor` warns
when it does.

### Without an embedding model

With `ANTAI_EMBED_MODEL=none`, learning needs no model at all, and search uses only the
keyword index. Before searching, the chat model turns each question into likely search
terms, such as identifiers and synonyms, so that "how do people sign in?" still finds
`check_password`. `ask` prints the terms it searched for, and the app shows them under each
answer. This is weaker than embeddings when a question's wording is far from the files', and
each question makes one extra, short model call. Each project needs one `learn` after
switching to or from `none`, because an index belongs to the embedding model that built it.

## Settings

Every setting has a default, and an environment variable overrides it. Set one for the
current terminal with `$env:NAME = "value"`, or for good with `setx NAME value` (then open a
new terminal).

| Variable | Default | Meaning |
|---|---|---|
| `ANTAI_BACKEND` | `llamacpp` | Where the models run: `llamacpp` or `ollama`. See [Where the models run](#where-the-models-run). |
| `ANTAI_CHAT_MODEL` | `gpt-oss-20b`; Ollama: `gpt-oss:20b` | Model that writes answers. With llama.cpp, a name in `~/.antai/models` (without `.gguf`) or a path to a `.gguf` file. |
| `ANTAI_SUMMARY_MODEL` | the chat model | Model that writes summaries |
| `ANTAI_EMBED_MODEL` | `nomic-embed-text` | Model that embeds chunks (changing it rebuilds the index). `none` means keyword search only ([more](#without-an-embedding-model)). |
| `ANTAI_THINK` | `high` | Reasoning effort: `low`, `medium` or `high`. Higher is slower but better for hard questions. |
| `ANTAI_WRITE_THINK` | `medium` | Highest reasoning effort for making files, in the app and with `antai write`. At `high`, gpt-oss often reasons through the whole context window before it writes anything ([more](#writing-files)). |
| `ANTAI_NUM_CTX` | `16384` | Context window for the chat model |
| `ANTAI_KEEP_ALIVE` | `30m` | How long models stay loaded between questions. The app starts loading them as you type a question, so the first answer doesn't wait for them. |
| `ANTAI_LLAMA_SERVER` | the newest in `~/.antai/llama.cpp` | llama.cpp only: the `llama-server` program to use |
| `ANTAI_MODEL_SOURCE` | none | llama.cpp only: a folder `antai setup` copies model files from, such as a network share |
| `ANTAI_TOP_K` | `12` | Excerpts retrieved per question |
| `ANTAI_CONTEXT_CHARS` | `30000` | Upper bound on excerpt text sent to the model |
| `ANTAI_CHUNK_CHARS` | `2400` | Target chunk size (changing it rebuilds the index) |
| `ANTAI_MAX_FILE_BYTES` | `1000000` | Larger files are skipped (CSV/TSV are previewed instead) |
| `ANTAI_MAX_PDF_BYTES` | `2000000` | Larger PDFs are skipped |
| `ANTAI_HOME` | `~/.antai` | Where indexes, chats, llama.cpp and model files are stored |
| `ANTAI_OLLAMA_URL` | `http://127.0.0.1:11434` | Ollama server. Proxy settings are ignored for a local address, so requests can't detour through a proxy. Pointing this at another machine sends your files and questions there; `antai doctor` warns when it does. |

## How it works

1. **Walk** the folder, applying ignore rules and skipping binary or oversized files.
2. **Chunk** each file so that it keeps its line numbers. Code is split along functions,
   classes and methods using tree-sitter. Markdown is split by heading, notebooks by
   cell and PDFs by page, data files become profiles, and anything else is split into
   overlapping line windows.
3. **Map the code**: tree-sitter's tags queries find each definition (with its enclosing
   class, e.g. `Store.put_file`) and each call site (with the function it's in). Imports
   are found per language and resolved to project files where possible.
4. **Embed** every chunk with `nomic-embed-text`, and store everything in
   `~/.antai/projects/<name>-<hash>/index.db` along with a full-text index. The learned
   folder itself is never written to: only a [file you ask for](#writing-files) is, and only if
   you save it there.
5. **Retrieve** with a hybrid search: vector similarity and BM25 keyword search
   (camelCase and snake_case aware), merged with reciprocal rank fusion. Without an
   embedding model, only the keyword search runs, on the question plus the search terms
   the chat model suggests for it.
6. **Answer** by passing `gpt-oss` the project overview, the summaries of the most relevant
   files and folders, code-graph facts about any function, class or file the question
   names (where it's defined, what calls it, what imports it), and as many of the best
   excerpts as fit the context budget. It is told to cite `path:start-end` for what it uses.

Re-running `learn` compares each file's size, modification time and content hash, so only
new or changed files are re-processed. Deleted files are removed from the index, and so are
their summaries and graph entries.

Learning keeps the embedding model busy: files are read several at a time (antivirus
scanning makes each file slow to open on Windows), and each batch of chunks is embedded
while the next files are chunked and mapped, so a large folder learns at about the speed
the model embeds.

## Project layout

All the code is in `src/antaigent/`, grouped by pipeline stage:

```
src/antaigent/
  cli.py, config.py, projects.py, __main__.py   app wiring and settings, used everywhere
  self_knowledge.py                             AntAIgent's knowledge of its own files
  ingest/     reading a folder: files, chunks, data profiles and code facts
  index/      building, updating and storing the index, summaries, watching for changes
  llm/        talking to models through llama.cpp or Ollama
  query/      gathering context for a question and building the prompt
  write/      making new files: planning, the prompts, the formats, checking and saving
  commands/   one file per antai command
  gui/        the desktop app
```

| File | What it does |
|---|---|
| `cli.py` | Creates the `antai` app and registers each command from `commands/`. |
| `config.py` | Holds every setting and its default, and reads `ANTAI_*` environment variable overrides. |
| `projects.py` | Decides where each project's index is stored under `~/.antai`, and remembers learned folders so commands know which project you mean. |
| `chats.py` | Saves the app's conversations per project in `chats.db`, with the files made in them, beside the index so rebuilds don't erase them. Also says which of the project's files were made in a chat. |
| `self_knowledge.py` | Finds AntAIgent's own folder, keeps the index of its README and code (`itself.db`) up to date, and decides when a question is about AntAIgent ([more](#questions-about-antaigent-itself)). |
| `__main__.py` | Lets you run the tool as `python -m antaigent` as well as `antai`. |
| `ingest/walker.py` | Finds the files worth indexing in a folder, applying `.gitignore`, `.antaiignore` and the built-in skip lists. |
| `ingest/chunking.py` | Splits each file into chunks that keep their line numbers: code by function and class (tree-sitter), Markdown by heading, notebooks by cell, PDFs by page, and other text in line windows. |
| `ingest/pdf.py` | Reads a PDF's text page by page with pypdf, adding the values filled into its form fields, and says why a PDF can't be read (password protected, scanned, damaged). |
| `ingest/profiling.py` | Profiles CSV, TSV, Parquet and Excel files with DuckDB (types, ranges, common values, empties, sample rows) and describes SQLite and GeoPackage tables. |
| `ingest/graph.py` | Finds definitions and call sites with tree-sitter tags queries, finds imports for each language, and resolves imports to project files. |
| `index/indexer.py` | Runs `learn`: walks the folder, works out which files changed, reads them a few at a time, then chunks, profiles and maps them. Each batch of chunks is embedded on a background thread while the next is prepared (without an embedding model, it isn't embedded), and saved to the store in one transaction. |
| `index/store.py` | The per-project SQLite database: file records, chunks, embeddings, the keyword index, the code graph and summaries, plus the queries that read them. |
| `index/summarize.py` | Has the chat model summarize each file, then each folder from its contents, then the project; fingerprints each summary so only stale ones are redone. |
| `index/watch.py` | Watches a folder for changes (with `watchfiles`) so the index can be brought up to date. |
| `llm/backend.py` | What every model backend offers (check models, load, embed, stream a chat reply), and `open_backend`, which gives the one `ANTAI_BACKEND` names. The rest of the code only uses this. |
| `llm/ollama.py` | The Ollama backend: a small client for the Ollama API. It lists models, creates embeddings, and streams chat replies, keeping the reasoning separate from the answer. |
| `llm/llamacpp.py` | The llama.cpp backend: starts one `llama-server` per model (local only, with an access key, freeing the GPU when idle), reuses running servers across commands, and streams chat replies the same way. |
| `llm/llamacpp_install.py` | `antai setup` for llama.cpp: downloads and checks llama.cpp from GitHub, and copies the model files from Ollama's store or `ANTAI_MODEL_SOURCE`, checking their SHA-256. |
| `llm/templates/gpt-oss.jinja` | OpenAI's chat template for gpt-oss, which llama.cpp needs and Ollama's model file lacks. |
| `llm/embed.py` | Turns chunks and questions into normalized vectors, adding the task prefixes some embedding models expect (such as nomic's `search_document:` and `search_query:`). |
| `query/retrieval.py` | Runs a meaning-based search and a keyword search, and merges the two rankings into one list of best matches. Without embeddings, only the keyword search runs. |
| `query/keywords.py` | For indexes without embeddings: asks the chat model which search terms the answer is likely to contain. |
| `query/context.py` | Gathers everything for one question: the search results, the project overview, relevant summaries, and graph facts about the symbols and files the question names. For a question about AntAIgent, it adds the best excerpts of AntAIgent's own files. Used by both `ask` and the app. |
| `query/answer.py` | Builds the prompt for the chat model: the instructions, the gathered notes, earlier turns of the conversation, and as many excerpts as fit the context budget. |
| `write/plan.py` | Decides whether a message wants an answer, a new file or a change to one that exists, and for a file, its name, the project file to follow and those to read. Finds the project's most typical workbook, and keeps files made in chats from being followed. |
| `write/draft.py` | Makes a file from that plan: gathers the project's material, and for a change the file as it is on disk, has the model describe the file and then write it, sends a problem back to the model once, and saves the file without replacing an existing one unless asked. Used by the app and `antai write`. |
| `write/formats.py` | The kinds of file AntAIgent writes, what the model is told about each, and how its reply becomes the file: text as written, a notebook from a `# %%` script. Also reads a notebook back as such a script, and checks each file without running it. |
| `write/excel.py` | Excel workbooks from the model's JSON: from scratch, or as a copy of an existing workbook with rows kept, changed or added. Shows the model what a workbook holds, keeps row numbers, matching rows and counts in line, and reports what it can't. |

**`commands/`**, one file per command:

| File | What it does |
|---|---|
| `learn.py` | `antai learn`: runs the indexer with a progress bar and prints a summary of what changed. |
| `ask.py` | `antai ask`: gathers context (bringing AntAIgent's own index up to date first, for a question about AntAIgent), streams gpt-oss's answer as rendered Markdown, then lists the sources and generation speed. |
| `write.py` | `antai write`: makes a file like the app does, for a file name you give, and saves it. Shows the description and progress, then the model's notes, what to check, the sources and the generation speed. |
| `search.py` | `antai search`: shows what retrieval finds for a query, with each result's rank in the vector and keyword searches, without calling the chat model. |
| `symbol.py` | `antai symbol`: where a symbol is defined, every place that calls it, and what it calls. |
| `deps.py` | `antai deps`: a file's imports (and the project files they resolve to) and the files that import it. |
| `summarize.py` | `antai summarize`: writes or refreshes file, folder and project summaries with a progress bar. |
| `overview.py` | `antai overview`: prints the project overview and the top-level folder summaries. |
| `watch.py` | `antai watch`: re-learns the project after each burst of file changes, optionally refreshing summaries too. |
| `gui.py` | `antai gui`: opens the desktop app. |
| `status.py` | `antai status`: summarizes a project's index (files, chunks, code graph, summaries, embedding model, last run) and lists skipped files with the reason. |
| `projects.py` | `antai projects`: lists every learned folder and whether its index still exists. |
| `doctor.py` | `antai doctor`: checks the model backend, the models, GPU use, the code parsers, how many of its own files AntAIgent has learned, and the optional extras (DuckDB, openpyxl, pypdf, watchfiles, PySide6). |
| `setup.py` | `antai setup`: one-time download of the code parsers, plus llama.cpp and its model files (llama.cpp) or a check that Ollama has the models. |
| `_common.py` | Helpers the commands share: console output, error messages, the `--path` option, and opening the right project's index. |

**`gui/`**, the desktop app:

| File | What it does |
|---|---|
| `app.py` | Starts the app (`antai gui` and `antai-gui`) and draws its icon. |
| `window.py` | The main window: toolbar, sidebar, tabs and status bar; runs learn, summarize and watch in the background and keeps the views up to date. |
| `panels.py` | The Ask tab, with the files made in it, the Search, File, Symbol and Overview tabs, and the sidebar's file tree, symbol finder and saved chats. |
| `widgets.py` | A code view with line numbers, syntax colouring and highlighted lines, and a browser whose links navigate the app. |
| `render.py` | Turns Markdown answers and code into the HTML Qt can display, and makes citations into links. |
| `workers.py` | Background jobs (learn, summarize, ask and make files, search, watch, model status), each on its own thread with its own database connection, and the warm-up that loads the models while a question is typed. |

The tests in `tests/` cover file discovery (`test_walker.py`), chunking (`test_chunking.py`),
data profiling (`test_profiling.py`), PDFs (`test_pdf.py`), the code graph (`test_graph.py`), indexing, incremental
updates, graph upkeep and search (`test_index_and_search.py`), learning when Ollama fails or is
cancelled part way (`test_learn_pipeline.py`), summaries (`test_summarize.py`), the Ollama
client (`test_ollama.py`), choosing a backend (`test_backends.py`), llama.cpp and its setup, against a fake server, GitHub and Ollama store
(`test_llamacpp.py`), keyword search without an embedding model (`test_keyword_search.py`),
answering questions about AntAIgent from its own files (`test_self_knowledge.py`),
planning and making files (`test_write.py`),
saved chats (`test_chats.py`), watching (`test_watch.py`), the
commands (`test_cli.py`) and the app (`test_gui.py`, run without a screen). `conftest.py`
provides the fake embedder that lets them run without Ollama.

## Development

Install the test tools as well, then run the tests from the AntAIgent folder with the
environment on:

```powershell
uv pip install -e ".[gui,dev]"
python -m pytest
```

The tests use a fake embedder, so they run without Ollama or llama.cpp.

## Roadmap

- **Phase 1 (done): question answering.** `learn`, `ask`, `search`, incremental indexing.
- **Phase 2 (done): understanding.** A symbol and import graph (`symbol`, `deps`, and graph
  facts in `ask`), file, folder and project summaries, profiling of data files (CSV,
  Parquet, Excel, SQLite and GeoPackage schemas), watch mode, and the desktop app.
- **Phase 3: agent.** A tool-using loop (search, read file, grep, query data with DuckDB),
  persistent memory and corrections, and proposed changes as diffs.
- **Phase 4: integration.** An MCP server so editors and other agents can use the index.
