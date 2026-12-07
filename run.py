"""Start MemoryVision on this laptop or on a chosen local network address."""

import argparse
from ipaddress import IPv4Address
from pathlib import Path
import subprocess
import sys


def main() -> int:
    parser = argparse.ArgumentParser(description="Start the MemoryVision Streamlit app.")
    parser.add_argument("--lan", type=IPv4Address, help="IPv4 address of the laptop on the demo network")
    parser.add_argument("--port", type=int, default=8501, help="Port for the web app")
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error("--port must be between 1 and 65535")
    if args.lan is not None and (args.lan.is_unspecified or args.lan.is_loopback or args.lan.is_multicast):
        parser.error("--lan requires the laptop's IPv4 address on the shared network")

    address = str(args.lan) if args.lan is not None else "127.0.0.1"
    project_dir = Path(__file__).resolve().parent
    command = [
        sys.executable, "-m", "streamlit", "run", "app.py",
        "--server.headless=true",
        f"--server.address={address}",
        f"--server.port={args.port}",
        f"--browser.serverAddress={address}",
        "--browser.gatherUsageStats=false",
    ]
    try:
        return subprocess.run(command, cwd=project_dir).returncode
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
