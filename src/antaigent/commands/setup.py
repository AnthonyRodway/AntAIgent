"""`antai setup`: one-time download of code parsers, plus llama.cpp and its model files
(llama.cpp) or a check for the models (Ollama)."""

from rich.markup import escape
from rich.progress import (
    BarColumn,
    DownloadColumn,
    Progress,
    TextColumn,
    TimeRemainingColumn,
)

from ..config import Settings
from ..ingest.chunking import CODE_LANGUAGES
from ..llm.backend import ModelError, open_backend
from ._common import console, fail, installed_grammars, report


def setup() -> None:
    """One-time setup (needs internet): download code parsers, then llama.cpp and its model
    files, or check that Ollama has the models."""
    import tree_sitter_language_pack as tslp

    settings = Settings.from_env()
    todo = sorted(set(CODE_LANGUAGES.values()) - installed_grammars())
    failed: list[str] = []
    with console.status("Downloading code parsers...") as spinner:
        for language in todo:
            spinner.update(f"Downloading {language} parser...")
            try:
                tslp.get_parser(language)
            except Exception as exc:
                failed.append(f"{language} ({type(exc).__name__})")
    console.print(f"[green]OK[/]   Code parsers: {len(todo) - len(failed)} downloaded, {len(failed)} failed.")
    if failed:
        console.print(f"[yellow]WARN[/] Not available: {', '.join(failed)}. Those files will use line-based splitting.")

    models = tuple(m for m in (settings.chat_model, settings.embedding) if m)
    if settings.backend == "llamacpp":
        _setup_llamacpp(settings, models)
        return
    try:
        with open_backend(settings) as client:
            missing = client.missing(models)
            commands = client.download_commands(missing)
    except ModelError as exc:
        fail(str(exc))
    if missing:
        console.print("[yellow]WARN[/] Missing Ollama models. Download with:")
        for command in commands:
            console.print(f"       {command}")
    else:
        console.print(f"[green]OK[/]   Ollama models present: {', '.join(models)}")


def _setup_llamacpp(settings: Settings, models: tuple[str, ...]) -> None:
    """llama.cpp from GitHub if it isn't installed, then the model files from Ollama's store or
    ANTAI_MODEL_SOURCE. Nothing comes from Hugging Face."""
    from ..llm.llamacpp import LlamaCpp, find_server, model_path
    from ..llm.llamacpp_install import get_model, install_llamacpp

    def bar(description: str):
        return Progress(TextColumn(f"  {escape(description)}"), BarColumn(), DownloadColumn(), TimeRemainingColumn(),
                        console=console, transient=True)

    exe = find_server(settings.home, settings.llama_server)
    if exe is None and settings.llama_server:
        fail(f"ANTAI_LLAMA_SERVER is {settings.llama_server}, which doesn't exist.")
    if exe is None:
        console.print("Downloading llama.cpp from github.com/ggml-org/llama.cpp...")
        with bar("llama.cpp") as progress:
            task = progress.add_task("", total=None)
            try:
                exe = install_llamacpp(
                    settings.home, lambda _name, done, total: progress.update(task, completed=done, total=total)
                )
            except ModelError as exc:
                fail(str(exc))
    console.print(f"[green]OK[/]   llama.cpp: {escape(str(exe))}", highlight=False)

    healthy = True
    models_dir = settings.home / "models"
    for name in models:
        if model_path(models_dir, name).is_file():
            console.print(f"[green]OK[/]   {escape(name)}: {escape(str(model_path(models_dir, name)))}", highlight=False)
            continue
        where, message = None, ""
        with bar(f"Copying {name}") as progress:
            task = progress.add_task("", total=None)
            try:
                where = get_model(
                    name, models_dir, settings.model_source,
                    lambda _name, done, total: progress.update(task, completed=done, total=total),
                )
            except ModelError as exc:
                message = str(exc)
        if where is None:
            healthy = False
            console.print(f"[yellow]WARN[/] {escape(message)}", highlight=False)
        else:
            console.print(f"[green]OK[/]   {escape(name)}: copied from {escape(where)} and checked", highlight=False)
    if healthy:
        with LlamaCpp(settings.home, server=settings.llama_server, keep_alive=settings.keep_alive) as client:
            for check in client.checks(models):
                report(check.level, check.message)
