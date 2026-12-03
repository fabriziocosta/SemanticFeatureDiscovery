from types import SimpleNamespace
import os
import subprocess

import pytest

from experiments.news20 import notebook_credentials as auth


@pytest.fixture
def config(monkeypatch):
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.setattr(auth, "sys", SimpleNamespace(platform="darwin"))
    return {
        "credentials": {"openrouter_macos_keychain": True},
        "discovery": {"provider": "openrouter"},
        "decision": {"provider": "openai"},
    }


def test_loads_key_into_kernel_once(monkeypatch, config, capsys):
    calls = []

    def read(args, **kwargs):
        calls.append(args)
        assert kwargs["capture_output"] and kwargs["timeout"] == 30
        return SimpleNamespace(stdout="mock-key\n", returncode=0)

    monkeypatch.setattr(auth.subprocess, "run", read)
    auth.prepare_notebook_credentials(config, "discovery", "decision", live=True)
    auth.prepare_notebook_credentials(config, "discovery", "decision", live=True)
    assert os.environ["OPENROUTER_API_KEY"] == "mock-key"
    assert calls == [["/usr/bin/security", "find-generic-password", "-s", "openrouter.ai", "-w"]]
    assert capsys.readouterr() == ("", "")


@pytest.mark.parametrize("case", ["env", "cache-only", "openai-only", "disabled", "non-mac"])
def test_skips_unneeded_keychain_reads(monkeypatch, config, case):
    monkeypatch.setattr(auth.subprocess, "run", lambda *a, **k: pytest.fail("Unexpected keychain read"))
    if case == "env":
        monkeypatch.setenv("OPENROUTER_API_KEY", "existing-key")
    elif case == "disabled":
        config.pop("credentials")
    elif case == "non-mac":
        monkeypatch.setattr(auth.sys, "platform", "linux")
    phase = "decision" if case == "openai-only" else "discovery"
    auth.prepare_notebook_credentials(config, phase, live=case != "cache-only")


@pytest.mark.parametrize("timeout", [False, True])
def test_keychain_errors_do_not_expose_raw_output(monkeypatch, config, timeout):
    def read(*args, **kwargs):
        if timeout:
            raise subprocess.TimeoutExpired("security", 30, output=b"secret")
        return SimpleNamespace(stdout="secret", returncode=1)

    monkeypatch.setattr(auth.subprocess, "run", read)
    with pytest.raises(RuntimeError, match="Keychain") as err:
        auth.prepare_notebook_credentials(config, "discovery", live=True)
    assert "secret" not in str(err.value)
    assert err.value.__suppress_context__ or not timeout
    assert "OPENROUTER_API_KEY" not in os.environ
