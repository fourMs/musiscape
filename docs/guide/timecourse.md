# The time-course of a recording, and what is in front

[Concerts & long recordings](concerts.md) finds the songs inside a live set. Some recordings have
no songs to find: a long improvisation, a concert of one continuous piece, a session in which the
question is *when the music moves, and in what*. A whole-track key
or tempo says nothing useful about such material. A per-second view does.

## Following a recording second by second: `music_timecourse`

`musiscape.examples.demo_piece` writes a synthetic piece to try this on: 180 s in three sections
of 60 s (C major plucks at 100 BPM, a low F-sharp minor drone, a bright A major passage at
140 BPM). It is the recording the figure below is drawn from.

```python
import musiscape as ms
from musiscape.io import load_recording

wav = ms.examples.demo_piece("/tmp/piece")     # /tmp/piece/synthetic-piece.wav
y, sr = load_recording(wav, sr=22050)
tc = ms.music_timecourse(y, sr)        # or ms.timecourse.music_timecourse
tc["t"]                                # one row per second
tc["keys"]                             # [(t, "C minor", 0.71), ...] per 30 s window
tc["register_midi"], tc["pulse_clarity"], tc["timbre_novelty"]
```

Everything is at one frame per second, on one clock, so the arrays sit beside a motion or gaze
track from another toolbox and can be correlated, segmented and drawn on the same width. What is
computed:

| key | what it is |
|---|---|
| `chroma` (12 × n) | chroma (energy per pitch class) of the harmonic component, after harmonic–percussive separation (HPSS), normalised per second |
| `chroma_entropy`, `tonal_clarity` | harmonic complexity, and how far one pitch class stands out |
| `keys` | windowed key by correlation with the default key profile (Temperley's; `features.KEY_PROFILE`): `(t, name, r)` |
| `hcdf` | harmonic change, the tonnetz distance between consecutive seconds |
| `tempogram`, `tempi`, `local_tempo`, `pulse_clarity` | onset-strength autocorrelation (how strongly the attacks repeat at each tempo), its argmax, and its peak-to-mean ratio |
| `tempo_windows` | beat-tracked tempo per 30 s window |
| `mfcc`, `centroid`, `flatness`, `harmonic_ratio` | timbre |
| `register_midi`, `register_spread` | energy-weighted pitch of the harmonic constant-Q spectrum, and its spread |
| `timbre_novelty` | Foote novelty (a peak where the sound changes character) on the MFCC self-similarity |

Read `pulse_clarity` before reading `local_tempo`. On non-metric music the tempogram is diffuse
and the argmax reports the absence of a pulse, not a pulse. A key that changes every window is a statement about the music (modal, wandering), not
a failure of the estimate.

## Summarising sections and drawing the time-course

```python
rows = ms.timecourse.section_summary(tc, boundaries=[60, 120])   # seconds
paths = ms.timecourse.timecourse_figures(tc, "/tmp/piece/analysis", prefix="piece_",
                                         title="Piece", boundaries=[60, 120])
```

`section_summary` folds the time-course into one row per section: key and its correlation,
median tempo, pulse clarity, harmonic complexity and change, brightness, flatness, harmonic share,
register and spread, level. `timecourse_figures` writes the chromagram with the windowed keys, the
tempogram with the windowed tempo, a five-panel time-course, and two *raw strips* (chromagram and
tempogram without axes) for a scrollable page that lays music beside motion.

From the command line, `musiscape timecourse <folder-of-recordings>` does all of this for every
file in a folder: `musiscape timecourse /tmp/piece` for the demo piece.

![The five-panel time-course of a synthetic piece in three 60-second sections (C major plucks, a low F-sharp minor drone, a bright A major passage): level, register, brightness, timbre and change, with the section boundaries as vertical lines.](../img/timecourse.png)

## What is in front: `instrument_foreground`

A single microphone gives one mixture. Without stems, the question "what happened when the violin
led, and when the electronics led" can only be answered with a set of *proxies*:

```python
fg = ms.instrument_foreground(y, sr)     # or ms.foreground.instrument_foreground
fg["pitched"], fg["low"], fg["noise"]     # 0–1 per second
labels = ms.foreground.foreground_labels(fg)   # "pitched" | "low" | "noise" | "mixed" | "quiet"
```

- **pitched**: harmonic energy between 180 Hz and 4 kHz, weighted by the voicing probability of
  a pitch tracker (pYIN) on the harmonic component. A bowed string, a voice or a wind instrument
  playing notes scores high, and so does a synthesiser with a clear pitch.
- **low**: energy below 180 Hz.
- **noise**: the percussive/residual component's energy, times spectral flatness.

`foreground_labels` gives one label per second only where one proxy clearly leads (a margin of
0.15 by default). The rest is `"mixed"`, and seconds below −55 dBFS are `"quiet"`. Most of a dense
mixture comes out as `"mixed"`. The continuous proxies are the useful output, and the labels
summarise their clearest moments.

These are proxies, not a separation. On the live-painting concert they were written for, the
pitched proxy followed the violin and the low and noise proxies the electronics, and that reading
was checked against photographs and an AudioSet tagger before it was used. Check other recordings
the same way, and use stems where they exist.

## Notes, not onsets: `transcribe_piano`

For a piano recording, an onset detector is a loss: it fires on attacks without saying how many
notes, at what pitch, how loud. `musiscape.transcribe` transcribes the piano part to note events
with the high-resolution model of Kong et al. (2021), as an optional extra:

```bash
pip install "musiscape[transcribe]"      # brings piano_transcription_inference and torch
musiscape transcribe recordings/         # <name>_notes.csv, _notes.mid, _notes_1hz.csv
```

```python
notes = ms.transcribe_piano(y, sr)        # onset_s, offset_s, midi, velocity per note
per = ms.transcribe.notes_per_second(notes, duration_s=len(y) / sr)
per["density"], per["pitch_mean"], per["velocity_mean"], per["pitch_spread"], per["sustain"]
```

The checkpoint (about 170 MB) downloads on first use. On a CPU the model runs at a few times real
time. It is for piano, and for recordings the piano dominates, and on a mixture it returns the
notes it believes it hears. On a piano improvisation the signal's onset detector had found 32 to 83
events per minute where the transcription hears 58 to 300, because chords and runs merge into
single attacks. Strokes and gestures should be aligned to the note onsets, and the
per-second density, pitch and velocity are the piano's own time-course to lay beside the one
above.
