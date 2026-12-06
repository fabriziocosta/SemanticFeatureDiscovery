"""Install a Desktop app that launches the local Studio server in Safari."""
import argparse
from contextlib import contextmanager
import json
from pathlib import Path
import plistlib
import shutil
import socket
import subprocess
import sys
import tempfile
import time
from urllib.request import ProxyHandler, build_opener

HERE = Path(__file__).absolute().parent
HOST = "127.0.0.1"
PORT = 8765
APP_NAME = "Semantic Studio"
BUNDLE_ID = "org.semantic-feature-discovery.studio-launcher"


@contextmanager
def launcher_lock(path):
    """Only one launcher may start the server at a time."""
    import fcntl

    with path.open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        yield


def studio_ready(port):
    opener = build_opener(ProxyHandler({}))
    try:
        with opener.open(f"http://{HOST}:{port}/api/config", timeout=1) as response:
            if not response.headers.get("Server", "").startswith("SemanticDiscovery "):
                return False
            config = json.load(response)
        return isinstance(config, dict) and "defaults" in config and "profiles" in config
    except (OSError, ValueError):
        return False


def port_in_use(port):
    with socket.socket() as sock:
        sock.settimeout(.5)
        return sock.connect_ex((HOST, port)) == 0


def ensure_server(server, logs, port=PORT, timeout=45):
    """Reuse our server, or start it without blocking on the browser."""
    logs.mkdir(parents=True, exist_ok=True)
    log_path = logs / "server.log"
    with launcher_lock(logs / "launcher.lock"):
        if studio_ready(port):
            return "already running"
        if port_in_use(port):
            raise RuntimeError(f"Port {port} is already in use by another app. No server was started.")
        with log_path.open("ab") as log:
            child = subprocess.Popen(
                [sys.executable, "-u", str(server), "--port", str(port)],
                cwd=server.parent.parent.parent,
                stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if studio_ready(port):
                return "started"
            if child.poll() is not None:
                raise RuntimeError(f"Studio failed to start. See {log_path} for details.")
            time.sleep(.25)
        raise RuntimeError(f"Studio is taking longer than expected. See {log_path} for details.")


def draw_app_icon(resources, scratch):
    """Draw the Studio corpus-map mark. The standard app icon works without Pillow."""
    try:
        from PIL import Image, ImageDraw
    except ImportError:
        return
    art = Image.new("RGBA", (1024, 1024))
    draw = ImageDraw.Draw(art)
    draw.rounded_rectangle((70, 70, 954, 954), radius=195, fill="#354f68")
    groups = [
        ("#95c8de", [(307, 320), (420, 267), (462, 389), (303, 460)]),
        ("#efca89", [(630, 339), (735, 420), (697, 538)]),
        ("#d2e0ed", [(431, 635), (532, 711), (651, 674)]),
    ]
    for color, points in groups:
        draw.line(points, fill=color, width=14, joint="curve")
        for x, y in points:
            draw.ellipse((x - 31, y - 31, x + 31, y + 31), fill=color)
    iconset = scratch / "Studio.iconset"
    iconset.mkdir()
    for size in (16, 32, 128, 256, 512):
        for scale, suffix in ((1, ""), (2, "@2x")):
            art.resize((size * scale,) * 2, Image.Resampling.LANCZOS).save(
                iconset / f"icon_{size}x{size}{suffix}.png")
    subprocess.run(
        ["/usr/bin/iconutil", "-c", "icns", str(iconset), "-o", str(resources / "Studio.icns")],
        check=True,
    )


def install(desktop):
    app = desktop / f"{APP_NAME}.app"
    if app.exists() or app.is_symlink():
        raise FileExistsError(f"{app} already exists. Move it aside before reinstalling.")
    # JSON string quoting also preserves spaces and quotes in AppleScript literals.
    python = json.dumps(sys.executable, ensure_ascii=False)
    script = json.dumps(str(Path(__file__).absolute()), ensure_ascii=False)
    source = f"""on run
    try
        do shell script (quoted form of {python} & " " & quoted form of {script} & " --launch")
    on error errorMessage
        display alert "{APP_NAME}" message errorMessage as critical
    end try
end run
"""
    with tempfile.TemporaryDirectory(prefix="studio-launcher-", dir="/tmp") as folder:
        scratch = Path(folder)
        staged = scratch / app.name
        subprocess.run(["/usr/bin/osacompile", "-o", str(staged), "-e", source], check=True)
        contents = staged / "Contents"
        resources = contents / "Resources"
        draw_app_icon(resources, scratch)
        info = contents / "Info.plist"
        props = plistlib.loads(info.read_bytes())
        props.update(CFBundleIdentifier=BUNDLE_ID, CFBundleDisplayName=APP_NAME)
        if (resources / "Studio.icns").exists():
            props["CFBundleIconFile"] = "Studio.icns"
        info.write_bytes(plistlib.dumps(props))
        subprocess.run(["/usr/bin/codesign", "--force", "--sign", "-", str(staged)], check=True)
        shutil.move(str(staged), str(app))
    return app


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--launch", action="store_true", help="Called by the installed app")
    args = parser.parse_args()
    if sys.platform != "darwin":
        parser.exit(1, "This launcher is for macOS.\n")
    try:
        if args.launch:
            logs = Path.home() / "Library" / "Logs" / "SemanticStudio"
            status = ensure_server(HERE / "server.py", logs)
            subprocess.run(["/usr/bin/open", "-a", "Safari", f"http://{HOST}:{PORT}/"], check=True)
            with (logs / "launcher.log").open("a") as log:
                print(f"{time.strftime('%Y-%m-%d %H:%M:%S')}  Studio {status}; opened Safari", file=log)
        else:
            print(install(Path.home() / "Desktop"))
    except (OSError, RuntimeError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
