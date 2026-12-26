"""GitHub's side: open the encrypted job, run watch.py, send the results back encrypted.

This log is public. Print no file names, no words from the video and no output of watch.py.
"""
import datetime
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import box

REPO, HERE, KEEP_DAYS = os.environ["GITHUB_REPOSITORY"], Path(__file__).parent, 7
STATE = ("proxy.mp4", "data.npz", "analysis.json")               # stays here (locked) so "look" needs no second upload


def gh(*a, check=True):
    return subprocess.run(["gh", *a, "-R", REPO], check=check, capture_output=True, text=True).stdout


def fetch(name, folder):
    gh("release", "download", "jobs", "-p", name, "-D", ".", "--clobber")
    box.unlock(name, folder)


def cleanup():
    now = datetime.datetime.now(datetime.timezone.utc)
    for a in json.loads(gh("release", "view", "jobs", "--json", "assets"))["assets"]:
        if (now - datetime.datetime.fromisoformat(a["createdAt"].replace("Z", "+00:00"))).days >= KEEP_DAYS:
            gh("release", "delete-asset", "jobs", a["name"], "-y")
            print("deleted one old box")


def is_hdr(video):
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v", "-show_entries", "stream=color_transfer", "-of",
                          "csv=p=0", str(video)], capture_output=True, text=True).stdout
    return "arib-std-b67" in out or "smpte2084" in out


def main():
    job = os.environ["JOB"]
    if not re.fullmatch(r"[0-9a-f]{12}", job):
        raise SystemExit("Not a job number.")
    t = time.time()
    out = Path("result")
    out.mkdir()
    try:
        fetch(f"in-{job}.bin", "job")
        todo = json.loads(Path("job/job.json").read_text(encoding="utf-8"))
        print(f"job received ({time.time() - t:.0f} s)", flush=True)
        if todo["kind"] == "analyze":
            video = Path("job") / todo["name"]
            if is_hdr(video):                                    # libplacebo needs a Vulkan driver; this one is software
                subprocess.run("sudo apt-get install -y -q mesa-vulkan-drivers", shell=True, stdout=subprocess.DEVNULL)
            cmd = ["analyze", str(video), "--out", str(out)]
        else:
            fetch(f"state-{todo['state']}.bin", out)
            cmd = ["look", str(out)]
        with open(out / "log.txt", "w", encoding="utf-8") as log:
            code = subprocess.run(["uv", "run", "--script", str(HERE / "watch.py"), *cmd, *todo["args"]],
                                  stdout=log, stderr=subprocess.STDOUT).returncode
        print(f"work {'done' if not code else 'FAILED, the reason is in the locked result'} ({time.time() - t:.0f} s)", flush=True)
        if not code and todo["kind"] == "analyze":
            box.lock({n: out / n for n in STATE}, f"state-{job}.bin")
            gh("release", "upload", "jobs", f"state-{job}.bin", "--clobber")
        back = [f for f in out.iterdir() if f.name not in STATE and (todo["kind"] == "analyze" or f.name[:4] in ("look", "log."))]
        box.lock({f.name: f for f in back}, f"out-{job}.bin")
        gh("release", "upload", "jobs", f"out-{job}.bin", "--clobber")
        print(f"result sent ({time.time() - t:.0f} s)", flush=True)
    finally:
        gh("release", "delete-asset", "jobs", f"in-{job}.bin", "-y", check=False)     # the video never stays behind
    sys.exit(code)


if __name__ == "__main__":
    cleanup() if sys.argv[1:] == ["cleanup"] else main()
