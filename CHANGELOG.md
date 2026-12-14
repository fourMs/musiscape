# Changelog

Written 2026-08-03, reconstructed from the tag history and the commits between tags. Entries before
that date are summaries of what the commits say rather than notes written at the time.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.0.0/); the project uses
[Semantic Versioning](https://semver.org/spec/v2.0.0.html) loosely while pre-1.0.

> **Release order, from 2026-08-12.** Moving music analysis out of ambiscape
> coupled these three releases, and shipping them out of order breaks things:
>
> 1. **micromotion** must go first. musiscape now needs `circular_sd` and
>    `rayleigh_from_R`, which exist only in the unreleased tree; PyPI has
>    1.2.1.
> 2. **musiscape** second. Until it ships, the published 0.4.0 still does
>    `from ambiscape import music`.
> 3. **ambiscape** last. Releasing it before musiscape breaks the published
>    musiscape 0.4.0, whose feature extraction imports the functions that
>    moved.
>
> **Resolved 2026-08-16.** micromotion 1.12.2 is on PyPI, so step 1 is done
> and musiscape is free to ship. ambiscape still goes last.
>
> **For 0.11.0, ambiscape 0.50.0 goes first.** The `tagging` extra asks for
> `ambiscape[ml]>=0.50`, which is not on PyPI until ambiscape 0.50.0 is released.


## [Unreleased]

### Fixed
- `pulse_clarity` scores its period refinement in chunks. The grid of candidate periods grows with the span of the recording and was scored against every onset at once, so memory grew with the square of the duration: 11 GB on a 151-minute lecture. The result is unchanged (2026-12-13).
- Recordings of an hour and more, such as DJ mixes, concerts and lectures, no longer run out of memory. The harmonic–percussive split in `extract_track`, `timecourse` and `instrument_foreground` held several full-length spectrograms at once and peaked near 10 GB on 56 minutes of audio; it now runs in 5-minute blocks through `features.hpss_blocked`, which brought the whole extraction of that recording to 6.35 GB. The blocks lie on the STFT hop grid with 5 s of padding, and on a 20-minute track the blocked split equalled the whole-signal split sample for sample (2026-12-13).
- `pulse_clarity` refines the beat period within half an autocorrelation frame. The integer lag left the period up to 2 % off, which over a four-minute track turned the phase round and cancelled the resultant: a metronome at 97.3 BPM scored 0.19, now 0.997. Periods of a third and a quarter of the beat are tried as well, so that onsets between beats no longer cancel the pulse (2026-12-10).

### Changed
- `tempo_bpm` is `features.estimate_tempo`: librosa's tempogram with a flat prior over 30 to 300 BPM, folded by octaves into 80 to 160 BPM (`TEMPO_FOLD`), instead of librosa's default log-normal prior at 120 BPM; the windowed tempo of `stability.tempo_stability` and the tempo of `music.tempogram` use it too. On the public Ballroom and GiantSteps Tempo sets the errors wrong even with octaves and thirds allowed fell from 30% to 14% and from 52% to 18%, and acc1 rose from 53% to 59% and from 45% to 59%; music above 160 BPM is reported at half its tempo. Databases built before this hold the old estimate until their recordings are extracted again (2026-12-14).

### Added
- `fifths_steps`: the centre of a recording's chroma on the circle of fifths as a position, 0 to 12 steps from C, stored beside `fifths_center`, which gives only the nearest note; `collection.flatten_record` fills it from the chroma for records extracted before the field existed, so a database rebuild adds it without new extraction (2026-12-14).
- The collection map has album outlines (`soundmap.group_spread` measures them against random sets of the same size; groups over `max_group` recordings, such as "Unknown Album", are no group), a time-lapse by release year, and a sound path between two recordings (`neighbour_graph`, `sound_path`), a chain of near neighbours in the full space that plays step by step. On 31,664 CD tracks the 2,223 albums spread 0.24 times as much as random sets; the path search in the page returns the Python function's path on three random pairs (2026-12-14).
- `music.steady_pitch_windows`: every window of a solo line scored for steadiness of pitch by pYIN (voiced fraction, share of frames more than 35 cents off, short broken notes), steadiest first, for choosing a soloist's excerpt. On a trumpet solo it ranks the windows as the script it replaces did, choosing the same 11 s; `own_tuning=True` measures deviation from the recording's own tuning instead of A440 (2026-12-14).
- `musiscape-mcp --audio-root` offers a `clip` tool: up to 30 s of one recording as MP3 (`io.clip_mp3`), from the middle unless a start is given, so that an answer can be listened to; `collection.recording_file` finds the file and refuses a path that leads outside the audio folder. Without `--audio-root` no audio leaves the server (2026-12-14).
- `categorize.cluster_vectors`: spherical k-means on embedding vectors, each category named by the words whose text vectors lie nearest its centre and by its most common tags with their shares; `relative=True` ranks the words against the other categories, so that a word near every centre does not name every mixed category. On 31,664 CD tracks in 20 categories, CLAP's first name was the most common genre tag for 8, against 1 with names and tags of different categories paired (2026-12-14).
- `musiscape.soundmap` and the `musiscape map` verb (extra `map`: scikit-learn, duckdb): a 2-D map of a collection database by its stored vectors, t-SNE after PCA to 50 dimensions, written as a self-contained HTML page (zoom, search, colour by genre, decade, tempo, mode or pulse, click to play when the audio folder is given) and a PNG; `neighbour_check` measures the share of neighbours the map keeps and the label agreement on the map, in full and shuffled, also among neighbours from other albums. On 31,664 CD tracks with CLAP vectors: 63% of map neighbours shared the genre tag, 66% in full, 14% shuffled (2026-12-14).
- `musiscape.link.recording_works` and `musicbrainz_get`: the works a MusicBrainz recording performs and their composers, with the composers' sort names, which are in Latin script where the name is not; at most one request a second, as MusicBrainz asks (2026-12-13).
- `musiscape.link`: AcoustID lookups of Chromaprint fingerprints (`acoustid_lookup`, and `acoustid_lookup_many`, which appends to a JSON-lines file and resumes), sending only the fingerprint and the duration in whole seconds, with retries when AcoustID is busy and `AcoustIDKeyError` when it refuses the key; and comparisons of titles and artist credits across spellings and partial classical titles (`normalise_name`, `artist_names`, `same_title`, `same_artist`), for checking one route to a recording's identity against another (2026-12-13).
- Key profiles by name: `features.KEY_PROFILES` holds "krumhansl" (Krumhansl & Kessler 1982) and "temperley" (Temperley 2007, from pitch-class frequencies in the Kostka–Payne corpus), and `features.estimate_key` and `timecourse.key_from_chroma` take `profile=`. On the mean chroma of 817 classical recordings whose title names their key, "temperley" gave that key for 56% against 42%; where only one of the two was right, it was "temperley" 135 times and "krumhansl" 22 (2026-12-13).
- `musiscape.genres`: free-text genre tags mapped to MusicBrainz genre names from a snapshot of MusicBrainz's genre list shipped with the package (CC0, fetched 2026-12-13), so that one genre spelled many ways ("Hip Hop/Rap", "Hip Hop Svensk", "hip.hop") is one name and tags that name no genre ("Other") give none. The whole tag is tried first, then its parts, then the longest run of words; accents are ignored; `ALIASES` and four `EXTRA` names (soundtrack, world music, Christian music, show tunes) cover common tags outside the list (2026-12-13).
- `musiscape.embed` (extra `embed`: torch, transformers): CLAP vectors of recordings, the mean of three 10-second windows at a quarter, a half and three quarters, with `laion/larger_clap_general`; `collection.add_embeddings`, `collection.similar` and `collection.vector_of` store and search them; `musiscape-mcp` offers a `similar` tool, by text or by another recording, when a database holds them. `ClapEmbedder` refuses a model with the logit scale of an untrained one, which `laion/larger_clap_music` on Hugging Face has (2026-12-13).
- `musiscape.collection` and the `musiscape-mcp` command (extra `qa`: duckdb, mcp): a collection's features, catalogue tables and views in one DuckDB file, one row per recording with a comment on every descriptor column, and a read-only query surface (one SELECT, no file or network access, a row and a time limit) served to a language model over the Model Context Protocol with the tools `schema`, `sql` and `describe_column`. `collection.results_agree` scores a model's query result against a reference result. A result carries `notes` when it looks like the answer to another question: a grouped row whose group is missing, so that an absent tag is ranked as a value, or an empty or zero result, usually a filter the question did not ask for (`collection.result_notes`) (2026-12-13).
- `musiscape.blocked`: the frame features of a long recording computed in 5-minute blocks on librosa's own frame grid, so that each equals the whole-signal value: silence trimming, RMS, spectral centroid and flatness, zero-crossing rate, the onset strengths of the decibel and the mel spectrogram (with their 80 dB floors gathered over all blocks first), the fine RMS of the TARTYP profile, the tuning estimate and the chroma. `extract_track(y, sr, block_s=300)` uses it for a recording longer than one block; `music.pulse_clarity` takes `env=` and `music.tartyp_profile` takes `frames=` to reuse what it computed. On a 56-minute recording every descriptor equalled the whole-signal extraction except the chroma, which differed by 1e-4, and the peak fell from 6.35 GB to 3.15 GB; a 151-minute lecture, killed above 10 GB before, peaked at 3.36 GB (2026-12-13).
- `features.hpss_blocked(y, sr, block_s=300, pad_s=5, **hpss_kw)`: librosa's harmonic–percussive split with memory bounded by the block rather than the recording; a signal no longer than one block gives librosa's result exactly (2026-12-13).
- `io.load` decodes a track longer than `long_s` (default 1200 s) with ffmpeg straight to mono at the target rate, which holds only the result; librosa decodes the whole file at its own rate and channel count first, about 2.5 GB for 56 minutes. Shorter tracks are read by librosa as before, so features already extracted keep their values (2026-12-13).
- `extract_track` stores `crest_db` (peak-to-RMS ratio) and `rms_dbfs` (RMS level). `dyn_range_db` is the spread of frame levels between sections and did not move with release year in rock and pop; peak-to-RMS fell from 18.7 dB in the 1980s to 14.1 dB in 1997 to 2002 on the same tracks (2026-12-11).
- `pulse_clarity` returns `R_null`, the R of the same number of onsets at random times, and `extract_track` stores it as `pulse_R_null`. `features.has_pulse(feat)` gates on `pulse_R >= 2 * pulse_R_null`, falling back to `pulse_R >= 0.1` for features without a null; thumbnail cards use it for the `~` before a tempo (2026-12-10).

### Added
- `extract_collection` and `musiscape extract` resume after an interruption: every finished track is appended to `features.partial.jsonl` and flushed to disk at once, a rerun extracts only the tracks not yet saved (or whose file or settings changed), and the run stops, keeping what it has, when the collection folder disappears. `features.json` is written in one step at the end (2026-12-10).

### Changed
- `musiscape-mcp`'s instructions warn that a lookup table can hold several rows per recording, so that a join repeats it, and say to count recordings with `count(DISTINCT audio_sha256)` or a view's one-row-per-recording columns. A local model counted AcoustID rows instead of recordings (31,052 for 8,164) until it was told (2026-12-13).
- The default key profile is Temperley's (2007), not Krumhansl and Kessler's: `features.KEY_PROFILE` is "temperley", and `key`, `key_conf`, the windowed keys, the time-course keys and the keyscape all change when a recording is analysed again. On 817 classical recordings whose title names their key it gave that key for 56% against 42%; `profile="krumhansl"` keeps the old estimate (2026-12-13).
- `timecourse.key_from_chroma` calls `features.estimate_key`, so the key has one implementation; `features.estimate_key` returns `("C major", 0.0)` for a flat chroma, as `key_from_chroma` did (2026-12-13).

## 0.11.0 — 2026-12-10

### Fixed
- The `transcribe` extra installs torch, which `piano_transcription_inference` imports without declaring it; without it the extra installed and transcription failed on import (2026-12-10).

### Added
- `examples.demo_concert` and `examples.demo_piece` write a seeded synthetic concert (365 s, three songs) and a synthetic piece (180 s, three sections) to a given or temporary folder. The concert and time-course guides and wiki pages run on them, and `scripts/generate_doc_figures.py` draws from the same functions.

### Fixed
- `figures.fingerprints` keeps at most four ticks per axis and writes small values in powers of ten, so the inharmonic-texture labels no longer run into each other.
- `timecourse_figures` smooths each curve as a mean over the points present, so the level, register, brightness and harmonic share no longer bend towards zero in the first and last 7 s of a recording.

### Changed
- Documentation: figures for the concert flatness split, the concert timeline, the tempogram and the time-course, drawn on seeded synthetic audio by `scripts/generate_doc_figures.py`; opening examples on the collections and features pages; docstring types so `mkdocs build --strict` passes.
- Documentation: `fingerprints.png`, `landscape.png` and `affinity.png` drawn by `scripts/generate_doc_figures.py` on `examples.demo_collection`, as `musiscape fingerprint` and `musiscape landscape` draw them.
- Tested on Python 3.13 and 3.14 as well as 3.10 and 3.12; the suite passes on 3.14 (2026-12-06).
- `setlist.align_setlist` tells names from ordinary words. A title of three or more capitalised
  words is a sentence and matches only as a phrase ("Machine Synchresis", never "Machine" or
  "Information"); people still match on a surname alone. A name that two acts share, a candidate
  who gives both the trial lecture and the introduction, names neither. The parts of a defence
  ("First", "Second", "Trial", "Thesis", "Committee") and "University" and "Professor" are generic.
  An introduction that names three or more acts is the programme being read out, the chair
  listing the committee or the host running through the evening, and places the piece by running
  order unless one of the names follows a hand-over cue, which now includes the English "I now call
  upon", "invite", "please welcome" and "come forward". On three PhD defences of 2026 the old scoring
  gave nearly every act of every part a score of 1.0 or more and assigned 6 of 12 parts wrongly;
  the new one assigns all 12 as the chair called them. `plan_tokens(acts)` exposes the names an act
  is recognised by, and `name_score(..., cues=False)` scores without the cue bonus.

### Added
- `musiscape.tagging`: concert segmentation from AudioSet posteriors (PANNs through
  `ambiscape.ml.tag_frames`, extra `musiscape[tagging]`, needs ambiscape ≥ 0.50). Group max over
  labels → weighted per-frame decision with a level gate → majority filter → run-length spans →
  per-class minimum durations → `absorb_other` (loud non-speech beside music is the piece: noise
  music, laptop sets) → `snap_to_songs` → `refine_music_onsets` (the start moves back to where the
  sound begins, so a click on a piece does not land after the first note). Same span vocabulary as
  `concert`, so the timeline and exports work unchanged. `concert.map_regions(..., method="panns")`
  and `musiscape segment --method panns [--device auto]` expose it. On a 9-act IMV concert it found
  all 9 pieces where the flatness heuristic found 7 and read the rock set as applause.
- `musiscape.setlist`: `load_setlist` (JSON list, or the first table of a `.docx` running order such
  as the IMV kjøreplan), `align_setlist` (names in the spoken introductions fuzzy-matched to acts,
  thank-yous to the previous act ignored, "vær så god X" / "ved X" counted extra, leftovers placed
  by running order or continued from the previous act, unmatched acts reported as `not_detected`)
  and `act_title`. `musiscape segment --setlist plan.docx` writes `setlist.json`; without
  transcripts the alignment is by running order alone.

## 0.10.0 — 2026-09-04

### Added
- `musiscape.transcribe`: piano transcription to note events (onset, offset, MIDI pitch,
  velocity) with the high-resolution model of Kong et al. (2021), as an optional extra
  `musiscape[transcribe]`; `notes_per_second` folds the notes onto the one-second clock
  (density, mean pitch, mean velocity, pitch spread, notes sounding). Onsets from the signal
  had merged chords and runs into single events — 32 to 83 per minute on a piano improvisation
  where the transcription hears 58 to 300 — and the note onsets are what strokes and gestures
  should be aligned to. CLI verb `transcribe <folder>`.

## 0.9.0 — 2026-09-03

### Added
- `musiscape.timecourse`: the per-second time-course of a recording — chroma of the harmonic
  component with entropy and clarity, windowed Krumhansl–Kessler keys, harmonic change (tonnetz
  HCDF), tempogram with local tempo and pulse clarity, MFCC/centroid/flatness/harmonic share,
  register as energy-weighted MIDI pitch with spread, and MFCC timbre novelty —
  `music_timecourse(y, sr)`, folded per section by `section_summary` and drawn by
  `timecourse_figures` (chromagram, tempogram, time-course, plus raw strips for a scrollable
  page). Written for a 56-minute live-painting concert whose single whole-track key hid a music
  of pedal points; a per-second view is what a long improvisation needs.
- `musiscape.foreground`: proxies for which kind of sound is in front when there is no
  multitrack — a *pitched* envelope (harmonic energy weighted by pYIN voicing), a *low* band and
  a *noise* envelope — with `foreground_labels` giving one label per second only where one proxy
  clearly leads. Proxies, not separation, and the docstring says so.
- CLI verb `timecourse <folder>`: writes the time-course CSV and figures for every recording in a
  folder.

## 0.8.0 — 2026-08-19

### Added
- `musiscape.examples`, so the documentation runs with no music of your own. Every guide
  pointed at `~/Music/my-collection`, a folder the reader may not have and which certainly does
  not hold what the text assumes. `examples.demo_collection(path)` writes two albums of three
  synthetic tracks, plucked against drone, chosen so the contrast the analysis is meant to find
  is genuinely there — about 1.3 MB, and every command in the guides works against it. The
  generators are the ones `tests/conftest.py` already used; the fixture imports them now rather
  than keeping its own copy, since a fixture that drifts from the shipped example tests
  something no user can reproduce.
- Every module named in the API reference is now reachable from `import musiscape`:
  `categorize`, `concert`, `corpus`, `features`, `figures`, `io`, `music`, `report`, `sonic`,
  `stability` and `thumbnails`, plus `open_collection`, `extract_collection`, `extract_track`
  and `load_features`. The package exported two names before this, so the documentation listed
  eleven modules a reader following it could not see, and anyone scripting the toolbox rather
  than driving its command line had to guess the import paths.
- `__dir__`, so tab completion in a notebook lists the same names.

### Changed
- The submodules resolve LAZILY, on first attribute access, through PEP 562 `__getattr__`.
  Importing them eagerly is the obvious way to write this and it is wrong: `figures` and
  `thumbnails` pull in matplotlib, so a bare `import musiscape` would drag the plotting stack
  into `musiscape sonic`, which needs none of it. That was not caught by review — the existing
  `test_sonic_does_not_import_the_plotting_stack` failed the moment the eager version was
  written, which is a test earning its keep.

## 0.7.3 — 2026-08-16

### Changed
- **`--min-gap` defaults to 12 s rather than 8.** Chosen from the stability of the answer rather
  than from taste. Near the flatness threshold the per-second decision is unstable: on the reference
  concert 17 % of frames sat within 0.2 of the Otsu cut, and a passage of continuous music at a
  steady −20 dB produced runs of up to eight non-music seconds. That concert yields nine songs at a
  gap of 8 s and eight at anything from 10 to 15, so the old default sat on a cliff and the new one
  is in the middle of the plateau. Real breaks between songs on that material ran 24 s and longer.


## 0.7.2 — 2026-08-16

### Fixed
- **The concert clock no longer drifts.** Frames were pooled by a rounded number of STFT hops, so at
  22.05 kHz with a 512 hop a "one second" frame was really 43 hops, or 0.99846 s. Every reported
  time therefore ran about 0.15 % late: two seconds by the end of a 23-minute camera file, four and
  a half across a 53-minute concert. It was enough for a span to end after the file it named, which
  made `songs.json` claim a length the clip beside it did not have, and it put every exported
  filename's timestamp progressively late. Pooling boundaries now come from time rather than from an
  accumulated frame count, and the frame count from the audio's real duration.


## 0.7.1 — 2026-08-16

### Changed
- The concert timeline carries its class colours on the waveform itself rather than in a separate
  ribbon above it. One lane shows both what happened and how loud it was, so an applause swell dying
  away looks different from a block saying only that applause occurred.


## 0.7.0 — 2026-08-16

### Added
- **A labelled timeline of a whole recording.** `segment` now classifies every second as `music`,
  `applause`, `voices`, `quiet` or `other`, writes `regions.json`, and draws `timeline.png`: one
  ribbon for a whole evening, with a level curve under it. Music is taken from the setlist so the
  ribbon and the song listing cannot disagree; the rest is decided from level, spectral flatness and
  how much that flatness moves. A syllable-rate modulation measure was tried for speech first and
  separates nothing on this material, where what does separate speech from a clapping room is that
  speech swings between voiced and unvoiced while a room is stationary.
- **Non-music spans exported for a soundscape toolbox.** `segment` writes everything that is not a
  song into `other/`, which `ambiscape analyze` reads as one session. The files are FLAC and each
  name leads with a `YYYYMMDD_HHMMSS` stamp from the recording's own start time, which is what lets
  the other toolbox put the evening on a real clock. The two packages meet at the file boundary and
  neither imports the other.
- `io.recording_start_time`, reading a container's `creation_time` or a filename stamp.

### Fixed
- **`segment` no longer reads its own output.** The default output folder sits inside the input
  folder and what it writes there is audio, so a recursive scan fed the second run the first run's
  songs: a three-file concert came back as eleven recordings and fifteen songs. `list_recordings`
  takes an `exclude` argument and the command passes its output folder.


## 0.6.2 — 2026-08-16

### Added
- Cross-toolbox agreement tests. Any measure appearing in more than one fourMs toolbox has a single
  owner, so musiscape's circular statistics are pinned against `micromotion`, which owns them, and
  against ambiscape's standalone copy when it happens to be installed. The ambiscape checks skip
  when it is not, since musiscape must not require it.

### Changed
- The related-toolboxes sections say plainly that each package runs on its own and that shared
  measures have one implementation, replacing a claim that musiscape reuses ambiscape's circular
  statistics, which stopped being true when they moved to micromotion.


## 0.6.1 — 2026-08-16

### Fixed
- **The `rhythm` card's beat-wheel inset is drawn again.** It was computed with a function imported
  from `ambiscape`, which is not a dependency, inside a `try` that swallowed the ImportError. The
  inset is documented behaviour, so for anyone installing musiscape from PyPI a documented feature
  was silently missing. It now uses `micromotion.circular`, which the package already requires.
- Stale cross-references and an install hint pointing at `ambiscape[music]` removed from
  `musiscape.music`, which has not lived in ambiscape for some time.

### Changed
- Description reworded to "A Python toolbox for analysing large music collections and long music
  recordings", which covers what `segment` added.
- Documentation and wiki rewritten for readers meeting the toolbox for the first time, with
  development history left to this file and to git.


## 0.6.0 — 2026-08-16

### Added
- **`musiscape.concert`: the songs inside a continuous recording.** The toolbox assumed one file is
  one track, so a live set averaged a whole evening into a single key and a single tempo. `segment`
  finds the songs first and writes one audio file per song plus a `songs.json` manifest; the folder
  it writes is an ordinary collection that every other verb accepts. Songs are separated from
  applause by **spectral flatness** rather than by level — an enthusiastic room is as loud as the
  band — with the threshold taken from each recording's own bimodal distribution, guarded so that a
  single-mode recording is not cut in half. A concert arriving as several camera files is one
  concert: a span that runs to the end of one file and resumes at the start of the next is joined,
  and the minimum-song test is applied after that join rather than before.
- **Video containers** (`.mp4`, `.mov`, `.mkv`, `.m4v`, `.avi`, `.mts`, `.m2ts`) are accepted by
  `segment`, decoded through ffmpeg, which is required only when such a file is actually handed
  over. Collections stay audio-only.
- `--min-song` and `--min-gap` on the command line.
- **`musiscape.stability`: whether an estimate held, not just what it averaged to.** `features`'
  two gates are whole-track averages, which catches a descriptor measuring noise but cannot tell
  that from one measuring four minutes of real music at too long a timescale. On live material the
  second case is the common one. `key_agreement`, `key_windowed`, `tempo_agreement` and
  `tempo_windowed_bpm` now travel beside the gated numbers in `features.json`, computed from the
  chromagram and onset envelope extraction already has in hand.
- **`figures`: labelled chromagram and tempogram per track**, at any `--width` (default 1920 px).
  The thumbnail cards stay unlabelled — they are for browsing; these are for reading numbers off.
- **`pdf`: a summary table of every track's estimates, then a page of figures per track.** Written
  with matplotlib's `PdfPages`, so no new dependency.

### Not added, deliberately
- **No single-number "is there a pulse" descriptor.** Two were implemented and measured against a
  real concert. Beat salience scored 1.58–1.93 on the songs and 1.50–1.67 on the applause between
  them; tempogram peak prominence scored 1.09–1.62 against 1.07–1.24. Both separate synthetic
  extremes cleanly and neither separates the real thing, because applause is itself rhythmic. An
  inter-beat regularity number failed earlier and more simply: `beat_track` fits one global grid, so
  its intervals cannot move when the tempo does. The reasoning is kept in `musiscape.stability` so
  the next person does not spend the afternoon rediscovering it.

### Fixed
- **`thumbnails` no longer dies on a collection whose audio sits in the root folder.** That album is
  named `"."`, and `"." + ".png"` is `..png` — a name Path reads as a dotfile with no suffix, so PIL
  could not infer a format and refused to save the contact sheet, losing the run after every card
  had been rendered. The README's own quickstart produces this album.

### Changed
- `cli` imports matplotlib lazily, at the verbs that plot. `segment` has no figures to draw and
  should not pay for the import.
- `feats_2hz` moves from `thumbnails` to `features`, and the album-name-to-filename rule from
  `thumbnails` to `io`. `sonic` reached into the plotting module for both, so an audio-only verb
  pulled in matplotlib — and pulled it in late, inside a process that had already loaded the audio
  stack, which on at least one machine segfaulted.

### Fixed
- **`sonic`'s medley for the root album is no longer a hidden file.** It was named `. medley.wav`,
  invisible on every Unix desktop.


## 0.5.0 — 2026-08-12

### Added
- **`musiscape.music`: the analysis this package was already built on.** Seven functions move here
  from `ambiscape.music` — `tempogram`, `chromagram`, `dominant_period`, `pulse_clarity`,
  `fifths_center`, `tonal_center_spread`, `tartyp_profile` — where they had lived in the soundscape
  toolbox while this one imported six of their symbols across `features.py`, `corpus.py` and
  `thumbnails.py`. Nothing was duplicated, so this was a relocation rather than a merge.

### Changed
- **musiscape no longer depends on ambiscape.** The dependency is now `micromotion>=1.8.0`, which
  owns circular statistics across the four toolboxes and gained `circular_sd` and `rayleigh_from_R`
  for this move. That also removes a packaging hazard: installing musiscape used to resolve
  ambiscape from PyPI, which could silently replace an editable checkout with a wheel of the same
  version number.

  The two session-aware functions did not travel. `load_w` and `run_session` know what an ambiscape
  `Session` is, and stayed there as a bridge — in the same sense as `musicalgestures._soundscape` is
  one the other way. MGT owns pixels, ambiscape owns samples, micromotion owns bodies, musiscape
  owns music, and each crossing is one small module that says so.

### Archived
- Deposited by hand on Zenodo on 2026-08-15 under concept DOI 10.5281/zenodo.21948999 (version DOI
  10.5281/zenodo.21949000). That concept is frozen at 0.5.0; every later release is under concept
  DOI 10.5281/zenodo.21964192.


## [Unreleased]

- Documentation: README gains "What you can reuse" and "What it does not do", naming Kinetics Toolkit, PyEyesWeb and librosa as the tools for what this package leaves out (2026-09-18).

### Changed
- **`features` documents two descriptors that answer when there is nothing to answer.** Neither is a
  bug and both mislead on any input that is not a music collection --- field recordings, broadcast
  audio, anything where "music" was decided by a detector rather than by a track listing.
  `tempo_bpm` is librosa's prior-based estimator and has no failure value: with no periodicity in the
  onset envelope it returns the tempogram bin nearest its 120 BPM prior, and white noise reproducibly
  gives 123.05 BPM. Measured on 704 five-minute spans of domestic television audio it returned five
  distinct values in all, 93 % of them exactly 123.0 and the rest adjacent grid points --- a result
  indistinguishable from noise. `pulse_R` is the gate: below about 0.1 there is no pulse for a tempo
  to describe. `key` and `key_conf` fail the same way through a near-uniform chroma, where the
  Krumhansl–Schmuckler correlation falls to whatever tiny bias survives and does so *consistently*,
  so a confidence split does not reveal it; `chroma_entropy` near its log2(12) ceiling is the gate.
  The spectral and temporal descriptors were unaffected on the same material and stay usable.

## [0.4.0] — 2026-08-08

### Fixed
- A worker killed by the operating system no longer loses the whole
  collection. Extracting features from a very long track costs several
  gigabytes in one process --- a three-quarter-hour span needed over six,
  and the kernel took the worker --- and that is not an exception: the
  process is gone, so the executor breaks and every future still pending
  dies with it. `extract_collection` used `ProcessPoolExecutor.map`, which
  re-raises on the first broken future, so one unlucky track cost all the
  others. Found on a domestic recording whose longest music span ran to
  forty-six minutes: it took the worker and seventy-one other tracks went
  with it, while the stage reported success.

### Added
- Tracks whose worker died are retried one at a time in their own process,
  with the analysis window capped to `retry_cap_s` (default 600 s) so the
  retry fits in memory. A capped result records `analysis_capped_s`, so a
  shortened window is visible in the output rather than implied by a
  duration that looks like a short track. `retry_cap_s=None` retries at
  full length, which will usually be killed again.
- Nothing is capped on the first attempt, so ordinary collections are
  extracted exactly as before. Only a track that has already proved fatal
  is analysed on a shorter window.

## [0.3.3] — 2026-08-08

### Fixed
- The package version has one source. `__version__` in
  `src/musiscape/__init__.py` is now the only place the number is written,
  and setuptools reads it from there through a dynamic version; the static
  `version` in `pyproject.toml` is gone. The two had drifted: 0.3.2 was
  released reporting itself as 0.3.1, because that bump edited
  `pyproject.toml` alone. Anything citing this toolbox by version is
  otherwise citing a number the installed package does not confirm.
  `tests/test_version.py` fails if a static version reappears in
  `pyproject.toml`, if the build stops reading the module attribute, or if
  the number setuptools would package differs from the one the module
  reports.

### Changed
- Documentation deploys through the Pages artifact flow, and the docs
  carry git revision dates (the house pattern across the toolboxes).
- `site/`, the local mkdocs build output, is ignored rather than sitting
  untracked in the working tree.

## [0.3.2] — 2026-08-06

### Changed
- Documentation overhaul: beginner-oriented README, verified command
  reference, neutral voice throughout docs, wiki, and docstrings; the
  seventeenth thumbnail style (`trajectory`) is now documented; missing
  `sonic` and `extract` commands added to the guides; new demo figures
  from genuine tool output.

## [0.3.1] — 2026-08-03

### Fixed
- **`__version__` said 0.1.0 while `pyproject.toml` said 0.3.0.** The package on PyPI had been
  announcing a version two releases behind what it actually was, and nothing checked. Both now agree.
- **CI had been red since 2026-08-01.** `test_stereo_card` imported `tests.conftest`, and there is
  no `tests/__init__.py`, so `tests` is not an importable package. It passed locally, where the
  working directory happened to make it resolve, and failed on every CI run. `from conftest import`
  is the form that works in both places.

### Changed
- Documentation prose follows the project's dash convention; two catalogues that had been built out
  of dashes are recast.
- Shared "Related toolboxes" section; live CI badge and supported Python versions in the README.

## [0.3.0] — 2026-07-25
### Added
- Sonic thumbnails.
- Stereo thumbnail style: pan-by-frequency field, goniometer, width.
- mkdocs documentation site with a style gallery and a deploy workflow.
### Changed
- TARSOM card uses a centre-periphery rose rather than gauge rows.

## [0.2.0] — 2026-07-25
### Added
- `tarsom` thumbnail style, after Schaeffer's seven morphological criteria.
- `schaeffer` thumbnail style: a typo-morphology object timeline.
- Circular styles: vinyl, spiral, tonnetz, arcs, with a beat-wheel inset.
- Freesound-style waveform thumbnail, coloured by spectral centroid.

## [0.1.0] — 2026-07-25
First release: a corpus analysis toolbox for music collections, with CI and PyPI
trusted-publishing workflows.
