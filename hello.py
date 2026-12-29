"""Modul 1. Uji Python, virtual environment, dan Git dari folder proyek."""
import platform
import shutil
import subprocess
import sys
from pathlib import Path

di_wsl = "microsoft" in platform.release().lower()
print("Hello from Python in Ubuntu on WSL2!" if di_wsl else f"Hello from Python on {platform.system()}!")
print("Lokasi Python:", sys.executable)
print("Python", platform.python_version(), "|", platform.platform())
print("Virtual environment aktif:", sys.prefix != sys.base_prefix)
print("Nama environment:", Path(sys.prefix).name)
if shutil.which("git"):
    print(subprocess.check_output(["git", "--version"], text=True).strip())
    for key in ("user.name", "user.email"):
        status = subprocess.run(["git", "config", "--get", key], capture_output=True)
        print(key, "tersedia" if status.stdout.strip() else "belum diatur")
else:
    print("Git belum terdeteksi.")
if platform.system() == "Linux":
    print("WSL terdeteksi:", "microsoft" in platform.release().lower())
    print(Path("/etc/os-release").read_text().splitlines()[0])
