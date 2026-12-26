"""Send a video to GitHub's machines to be watched, and bring the results back. The laptop only locks, sends, receives.

  python cloud.py analyze clip.mp4 [--out DIR] [--frames N] [--start S --end S] [--lang hi] [--model small] [--no-words]
  python cloud.py look DIR --at 12.3-13.1 [--at 20-21] [--step 1] [--size 372] [--max-sheets 6]
  python cloud.py publish       push changed scripts to the public repo
  python cloud.py setup         once: make the key, the repo secret and the "jobs" release

Needs Python 3.11.4+, git, and gh signed in as the owner of the repo. No other packages.
"""
import argparse
import hashlib
import json
import os
import re
import secrets
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import box

REPO = os.environ.get("RENDER_REPO", "aniketkumargaikwad/cloud-render")
HERE = Path(__file__).resolve().parent                           # resolve() follows the link in ~/.claude/skills
ENV = HERE.parents[3] / ".env"                                   # the project that owns this skill
SCRIPTS = ("box.py", "cloud.py", "eartest.py", "feel.py", "feel.py.lock", "pitch.py", "runner.py", "selftest.py", "sheets.py", "sound.py", "watch.py")
sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)


def gh(*a, check=True, limit=60, tries=1, **k):
    """limit: seconds before a stalled connection is given up. tries: only for calls that are safe to repeat."""
    for left in range(tries - 1, -1, -1):
        try:
            r = subprocess.run(["gh", *a], capture_output=True, text=True, encoding="utf-8", timeout=limit, **k)
            problem = r.stderr.strip()[-400:] if r.returncode else ""
        except subprocess.TimeoutExpired:
            r, problem = None, f"no answer within {limit} seconds"
        if r and not problem:
            return r.stdout
        if left:
            time.sleep(3)
    if check:
        raise SystemExit(f"GitHub said no ({' '.join(a[:3])}): {problem}")
    return r.stdout if r else ""


def load_key():
    if "RENDER_KEY" not in os.environ:
        found = re.search(r"^RENDER_KEY=(\S+)", ENV.read_text(encoding="utf-8") if ENV.exists() else "", re.M)
        if not found:
            raise SystemExit(f"No RENDER_KEY in {ENV}. Run: python cloud.py setup")
        os.environ["RENDER_KEY"] = found[1]


def same_code():
    """The public repo must hold exactly the scripts in this folder."""
    there = {f["path"]: f["sha"] for f in json.loads(gh("api", f"repos/{REPO}/git/trees/HEAD:scripts", tries=4))["tree"]}
    for name in SCRIPTS:
        data = (HERE / name).read_bytes()
        if there.get(name) != hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest():
            raise SystemExit(f"{name} differs from the public repo. Run: python cloud.py publish")


def run_job(todo, files, out):
    load_key()
    same_code()
    job, t = secrets.token_hex(6), time.time()
    say = lambda text: print(f"[{time.time() - t:4.0f} s] {text}")
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        (tmp / "job.json").write_text(json.dumps(todo), encoding="utf-8")
        parcel = tmp / f"in-{job}.bin"
        box.lock({"job.json": tmp / "job.json"} | files, parcel)
        say(f"locked, sending {parcel.stat().st_size / 1e6:.1f} MB")
        gh("release", "upload", "jobs", str(parcel), "-R", REPO, "--clobber", limit=max(180, parcel.stat().st_size / 50_000), tries=3)
        parcel.unlink()
        gh("workflow", "run", "watch.yml", "-R", REPO, "-f", f"job={job}")
        say("sent, GitHub's machine is starting")
        run = None
        while not run or run["status"] != "completed":
            time.sleep(4)
            runs = json.loads(gh("run", "list", "-R", REPO, "-w", "watch.yml", "-L", "20", "--json", "displayTitle,status,conclusion,url", tries=20))
            new = next((r for r in runs if job in r["displayTitle"]), None)
            if new and (not run or new["status"] != run["status"]):
                say(f"{new['status'].replace('_', ' ')}   {new['url']}" if not run else new["status"].replace("_", " "))
            run = new or run
            if not run and time.time() - t > 600:
                raise SystemExit("GitHub did not start the job within 10 minutes. See the Actions tab.")
        gh("release", "download", "jobs", "-R", REPO, "-p", f"out-{job}.bin", "-D", str(tmp), "--clobber",
           check=run["conclusion"] == "success", limit=120, tries=5)
        parcel = tmp / f"out-{job}.bin"
        if not parcel.exists():
            raise SystemExit(f"The job stopped before it had a result: {run['url']}")
        box.unlock(parcel, tmp / "back")
        gh("release", "delete-asset", "jobs", parcel.name, "-R", REPO, "-y", check=False)
        log = (tmp / "back" / "log.txt").read_text(encoding="utf-8")
        if run["conclusion"] != "success":
            raise SystemExit("It failed on GitHub's machine:\n" + log[-2500:])
        out.mkdir(parents=True, exist_ok=True)
        got = sorted(f for f in (tmp / "back").iterdir() if f.name != "log.txt")
        for f in got:
            shutil.copy(f, out / f.name)
        say("result is back")
    return job, log, [out / f.name for f in got]


def analyze(o, extra):
    video = Path(o.video).resolve()
    if not video.is_file():
        raise SystemExit(f"No such file: {video}")
    if video.stat().st_size > 1.95e9:
        raise SystemExit("GitHub takes files up to 2 GB. Send a shorter video.")
    out = Path(o.out).resolve() if o.out else Path.cwd() / "work" / "watch" / re.sub(r"[^\w-]+", "-", video.stem).strip("-")
    if out == video.parent or video.is_relative_to(out):
        raise SystemExit("Refusing to write into the folder that holds the video. Pass another --out.")
    job, log, files = run_job(dict(kind="analyze", name=video.name, args=extra), {video.name: video}, out)
    (out / "cloud.json").write_text(json.dumps(dict(job=job, video=str(video))), encoding="utf-8")
    first = [f"{l}" for l in log.splitlines() if l.startswith("Done in") or "Whisper" in l or l.startswith(("NO ", "Voice, sounds")) or "no speech" in l]
    print("\n".join(first), "Read in this order:", *(f"  {out / n}" for n in ("SUMMARY.md", "overview.jpg")),
          *(f"  {f}" for f in files if f.suffix == ".jpg" and f.name != "overview.jpg"), sep="\n")


def look(o, extra):
    out = Path(o.folder).resolve()
    if not (out / "cloud.json").exists():
        raise SystemExit(f"{out} has no analysis yet: run analyze first.")
    state = json.loads((out / "cloud.json").read_text(encoding="utf-8"))["job"]
    if f"state-{state}.bin" not in gh("release", "view", "jobs", "-R", REPO, "--json", "assets", tries=4):
        raise SystemExit("GitHub keeps a watched video for 7 days, and this one is gone. Run analyze again.")
    _, _, files = run_job(dict(kind="look", state=state, args=extra), {}, out)
    print("Every frame you asked for:", *(f"  {f}" for f in files), sep="\n")


def me():
    u = json.loads(gh("api", "user"))
    if u["login"].lower() != REPO.split("/")[0].lower():
        raise SystemExit(f"gh is signed in as {u['login']}. Run: gh auth switch --user {REPO.split('/')[0]}")
    return u["login"], f"{u['id']}+{u['login']}@users.noreply.github.com"     # never the real address in a public repo


def publish(o, extra):
    name, mail = me()
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        git = lambda *a: subprocess.run(["git", "-c", "core.autocrlf=false", "-c", f"user.name={name}", "-c", f"user.email={mail}", *a],
                                        cwd=tmp, check=True, capture_output=True, text=True).stdout
        git("clone", "-q", f"https://github.com/{REPO}.git", ".")
        for f in SCRIPTS:
            (Path(tmp) / "scripts").mkdir(exist_ok=True)
            shutil.copy(HERE / f, Path(tmp) / "scripts" / f)
        shutil.copytree(HERE.parent / "github" / "workflows", Path(tmp) / ".github" / "workflows", dirs_exist_ok=True)
        shutil.copy(HERE.parent / "github" / "README.md", Path(tmp) / "README.md")
        (Path(tmp) / ".gitignore").write_text("__pycache__/\n*.bin\n.env\n*.mp4\n*.mov\n*.mp3\n*.wav\n", newline="\n")
        git("add", "-A")
        changed = git("status", "--short").strip()
        if not changed:
            return print("The public repo is already up to date.")
        git("commit", "-q", "-m", o.message + "\n\nCo-Authored-By: Claude Opus 5.6 <noreply@anthropic.com>")
        git("push", "-q", "origin", "HEAD:main")
        print("Published to the public repo:", changed, sep="\n")


def setup(o, extra):
    me()
    text = ENV.read_text(encoding="utf-8") if ENV.exists() else ""
    if not re.search(r"^RENDER_KEY=\S+", text, re.M):
        with open(ENV, "a", encoding="utf-8") as f:
            f.write(("" if not text or text.endswith("\n") else "\n") + f"RENDER_KEY={secrets.token_urlsafe(48)}\n")
    load_key()
    gh("secret", "set", "RENDER_KEY", "-R", REPO, input=os.environ["RENDER_KEY"])     # by pipe, so it is never on a command line
    if '"jobs"' not in gh("release", "list", "-R", REPO, "--json", "tagName"):
        gh("release", "create", "jobs", "-R", REPO, "--prerelease", "--title", "Locked jobs",
           "--notes", "Encrypted parcels on their way to and from the workflow. Deleted after 7 days at the latest.")
    print("Ready: key saved, secret set, release made.")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(required=True)
    a = sub.add_parser("analyze")
    a.add_argument("video")
    a.add_argument("--out")
    a.set_defaults(run=analyze)
    l = sub.add_parser("look")
    l.add_argument("folder")
    l.set_defaults(run=look)
    b = sub.add_parser("publish")
    b.add_argument("-m", "--message", default="Update the scripts")
    b.set_defaults(run=publish)
    sub.add_parser("setup").set_defaults(run=setup)
    o, extra = p.parse_known_args()                              # everything else goes to watch.py as it is
    o.run(o, extra)


if __name__ == "__main__":
    main()
