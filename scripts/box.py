"""Lock files into one encrypted box, and open it again. The render repo is public, so nothing travels unlocked."""
import os
import shutil
import subprocess
import tarfile
from pathlib import Path

CIPHER = ["-aes-256-cbc", "-pbkdf2", "-iter", "200000", "-pass", "env:RENDER_KEY"]


def openssl():
    found = shutil.which("openssl")
    git = Path(os.environ.get("ProgramFiles", "")) / "Git" / "mingw64" / "bin" / "openssl.exe"   # comes with Git for Windows
    if not found and not git.exists():
        raise SystemExit("openssl is missing (it comes with Git for Windows).")
    return found or str(git)


def lock(files, box):
    """files: {name inside the box: path}. Streams, so a big video never fills the memory."""
    p = subprocess.Popen([openssl(), "enc", *CIPHER, "-salt", "-out", str(box)], stdin=subprocess.PIPE)
    with tarfile.open(fileobj=p.stdin, mode="w|") as t:
        for name, path in files.items():
            t.add(path, arcname=name)
    p.stdin.close()
    if p.wait():
        raise SystemExit("Could not encrypt.")


def unlock(box, folder):
    p = subprocess.Popen([openssl(), "enc", "-d", *CIPHER, "-in", str(box)], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    try:
        with tarfile.open(fileobj=p.stdout, mode="r|") as t:
            t.extractall(folder, filter="data")
    except tarfile.TarError:
        raise SystemExit("Could not open the box: wrong key or damaged file.") from None
    p.stdout.read()
    if p.wait():
        raise SystemExit("Could not open the box: wrong key or damaged file.")
