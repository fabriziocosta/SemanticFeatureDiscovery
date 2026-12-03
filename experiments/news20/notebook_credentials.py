"""Optional local credential bootstrap for live News20 notebooks."""
import os
import subprocess
import sys


def prepare_notebook_credentials(config, *phases, live):
    """Load the selected OpenRouter credential into this kernel, never into artifacts."""
    if (not live or os.getenv("OPENROUTER_API_KEY")
            or not any(config[phase].get("provider") == "openrouter" for phase in phases)
            or not config.get("credentials", {}).get("openrouter_macos_keychain", False)
            or sys.platform != "darwin"):
        return

    try:
        result = subprocess.run(
            ["/usr/bin/security", "find-generic-password", "-s", "openrouter.ai", "-w"],
            capture_output=True, text=True, timeout=30, check=False,
        )
    except subprocess.TimeoutExpired:
        raise RuntimeError(
            "Timed out reading the OpenRouter key from macOS Keychain. "
            "Allow the Keychain prompt and rerun, or launch Jupyter with OPENROUTER_API_KEY."
        ) from None
    except OSError:
        raise RuntimeError(
            "Could not open macOS Keychain. Launch Jupyter with OPENROUTER_API_KEY instead."
        ) from None
    if result.returncode or not result.stdout.strip():
        raise RuntimeError(
            "Could not read the Keychain item 'openrouter.ai'. Check its access in Keychain Access "
            "or launch Jupyter with OPENROUTER_API_KEY."
        )
    os.environ["OPENROUTER_API_KEY"] = result.stdout.strip()
