"""Main Typer CLI entrypoint for ripot."""

from __future__ import annotations

import typer

from ripot import __version__
from ripot.cli.collect import collect_command
from ripot.cli.dataset import dataset_app
from ripot.cli.doctor import doctor_command
from ripot.cli.eval import eval_command

app = typer.Typer(
    name="ripot",
    help="Evidence-grounded repository triage and verification CLI.",
    no_args_is_help=True,
)


def _version_callback(show_version: bool) -> None:
    if show_version:
        typer.echo(f"ripot {__version__}")
        raise typer.Exit()


@app.callback()
def main(
    version: bool = typer.Option(
        False,
        "--version",
        "-V",
        callback=_version_callback,
        is_eager=True,
        help="Show the ripot version and exit.",
    ),
) -> None:
    """Evidence-grounded repository triage and verification pipeline."""


app.command(name="doctor")(doctor_command)
app.command(name="collect")(collect_command)
app.add_typer(dataset_app, name="dataset")
app.command(name="eval")(eval_command)


if __name__ == "__main__":
    app()
