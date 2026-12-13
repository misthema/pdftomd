"""The `pdftomd` dispatcher."""

import pytest

from pdftomd import __version__, cli


def test_no_arguments_shows_usage(capsys):
    assert cli.main([]) == 1
    out = capsys.readouterr().out
    assert "usage: pdftomd" in out
    assert "convert" in out and "extract" in out


@pytest.mark.parametrize("flag", ["-h", "--help", "help"])
def test_help_exits_cleanly(flag, capsys):
    assert cli.main([flag]) == 0
    assert "commands:" in capsys.readouterr().out


@pytest.mark.parametrize("flag", ["-V", "--version"])
def test_version(flag, capsys):
    assert cli.main([flag]) == 0
    assert __version__ in capsys.readouterr().out


def test_unknown_command_is_an_error(capsys):
    assert cli.main(["frobnicate"]) == 1
    assert "unknown command" in capsys.readouterr().err


def test_every_documented_command_exists():
    for name in cli.COMMANDS:
        module = cli._load(name)
        assert callable(module.run), f"{name} has no run()"


def test_unknown_command_is_not_loadable():
    with pytest.raises(ValueError):
        cli._load("nonsense")


def test_convert_is_dispatched(tmp_path, capsys):
    assert cli.main(["convert", str(tmp_path / "absent.pdf")]) == 1
    assert "not found" in capsys.readouterr().err.lower()


def test_subcommand_help_is_the_modules_own(capsys):
    with pytest.raises(SystemExit) as excinfo:
        cli.main(["convert", "--help"])
    assert excinfo.value.code == 0
    out = capsys.readouterr().out
    assert "pdftomd convert" in out
    assert "--no-llm" in out


def test_batch_requires_an_action():
    assert cli.main(["batch"]) == 1


def test_batch_unknown_action(capsys):
    assert cli.main(["batch", "wat"]) == 1
    assert "unknown batch action" in capsys.readouterr().err
