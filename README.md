# cloud-render

Watches a video frame by frame together with its sound, on GitHub's machines.

`scripts/watch.py` measures every frame (cuts, transitions, movement) and the sound that plays with it (beats, hits,
loudness, words), then draws contact sheets: each picture with its own piece of sound underneath. `scripts/feel.py` adds
tone of voice, feelings, laughter-type sounds and the mood of the music.

- `watch` runs one job. `scripts/cloud.py` starts it from a computer and brings the result back.
- `selftest` checks the scripts after every change: made-up videos with known cuts, beats and pitch, and an ear test on
  public recordings with known feelings, laughs and music. How the models were chosen is on the `bench` branch.
- `cleanup` deletes old parcels every day.

Videos and results only pass through here locked (AES-256). The files in the `jobs` release are those parcels: the video
is deleted as soon as its job ends, everything else after 7 days at the latest.
