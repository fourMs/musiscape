"""Command line: ``musiscape <verb> <collection-folder>``."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from . import categorize, corpus, features, report
from .io import open_collection


def _out(args, coll) -> Path:
    return Path(args.out) if args.out else coll.root / "analysis"


def main(argv=None):
    """Entry point for the ``musiscape`` command."""
    p = argparse.ArgumentParser(
        prog="musiscape",
        description="Analyse a music collection: corpus fingerprints, "
                    "similarity landscape, honest categories.")
    p.add_argument("verb", choices=["probe", "extract", "fingerprint",
                                    "landscape", "categorize", "report",
                                    "thumbnails", "poster", "sonic",
                                    "segment", "figures", "pdf", "timecourse", "transcribe", "map"])
    p.add_argument("folder", help="collection root (albums = subfolders); "
                                  "for segment, timecourse and transcribe, a folder of recordings; "
                                  "for map, a collection database")
    p.add_argument("-o", "--out", help="output folder (default <root>/analysis)")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--duration", type=float,
                   help="analyse only the first N seconds per track")
    p.add_argument("-k", type=int, help="number of categories (default: auto)")
    p.add_argument("--style", default="mel",
                   help="thumbnail style: mel|chroma|tempo|combo|barcode|"
                        "ssm|trajectory|keyscape|rhythm|wave|vinyl|spiral|tonnetz|arcs|schaeffer|tarsom|stereo (default mel); poster accepts barcode|vinyl")
    p.add_argument("--min-song", type=float, default=60.0,
                   help="segment: shortest span counted as a song (s)")
    p.add_argument("--min-gap", type=float, default=12.0,
                   help="segment: shortest break that ends a song (s)")
    p.add_argument("--width", type=int, default=1920,
                   help="figures: export width in pixels (default 1920)")
    p.add_argument("--method", default="heuristic", choices=["heuristic", "panns"],
                   help="segment: region classifier; panns needs ambiscape[ml]")
    p.add_argument("--device", default=None,
                   help="segment --method panns: cpu, cuda or auto (default: ambiscape's, cpu)")
    p.add_argument("--setlist", default=None,
                   help="segment: running order (.docx table or .json) to align the songs to")
    p.add_argument("--vectors", default="clap",
                   help="map: the set of vectors in the database (default clap)")
    p.add_argument("--audio-root", default=None,
                   help="map: folder the database's paths are relative to, so a click plays the recording")
    p.add_argument("--title", default=None, help="map: the page's title")
    args = p.parse_args(argv)

    # map takes a collection database with stored vectors, not a folder.
    if args.verb == "map":
        from . import soundmap
        db = Path(args.folder).expanduser().resolve()
        out = (Path(args.out) if args.out else db.parent / "map").expanduser().resolve()
        c = soundmap.collection_map(db, out, name=args.vectors, audio_root=args.audio_root,
                                    title=args.title or f"{db.stem} map")
        line = f"{c['n']} recordings; {100 * c['kept']:.0f}% of {c['k']} nearest neighbours kept"
        if "label_map" in c:
            line += (f"; same {c['label_column']} among neighbours {100 * c['label_map']:.0f}% "
                     f"on the map, {100 * c['label_full']:.0f}% in full, "
                     f"{100 * c['label_chance']:.0f}% shuffled")
        print(line)
        print(out / "map.html")
        return

    # transcribe: piano note events per recording (optional extra), and the notes folded per second.
    if args.verb == "transcribe":
        import csv
        from . import transcribe as trm
        from .io import list_recordings, load_recording
        root = Path(args.folder).expanduser().resolve()
        out = (Path(args.out) if args.out else root / "analysis").expanduser().resolve()
        out.mkdir(parents=True, exist_ok=True)
        for path in list_recordings(root, exclude=[out]):
            y, sr = load_recording(path, sr=trm.MODEL_SR, duration=args.duration)
            notes = trm.transcribe_piano(y, sr, midi_path=str(out / f"{path.stem}_notes.mid"))
            notes.to_csv(out / f"{path.stem}_notes.csv", index=False, float_format="%.4f")
            per = trm.notes_per_second(notes, len(y) / sr)
            with open(out / f"{path.stem}_notes_1hz.csv", "w", newline="") as fh:
                w = csv.writer(fh); w.writerow(["t", "density", "pitch_mean", "velocity_mean", "pitch_spread", "sustain"])
                for i in range(len(per["t"])):
                    w.writerow([per["t"][i], per["density"][i], per["pitch_mean"][i], per["velocity_mean"][i], per["pitch_spread"][i], per["sustain"][i]])
            print(f"{path.stem}: {len(notes)} notes, {len(notes) / (len(y) / sr / 60):.0f}/min -> {out}")
        return

    # timecourse also takes a folder of recordings: one CSV, one section table and three
    # figures per file, at one row per second.
    if args.verb == "timecourse":
        import csv
        from . import timecourse as tcm
        from .io import list_recordings, load_recording
        root = Path(args.folder).expanduser().resolve()
        out = (Path(args.out) if args.out else root / "analysis").expanduser().resolve()
        out.mkdir(parents=True, exist_ok=True)
        for path in list_recordings(root, exclude=[out]):
            y, sr = load_recording(path, sr=22050, duration=args.duration)
            tc = tcm.music_timecourse(y, sr)
            stem = path.stem
            with open(out / f"{stem}_timecourse.csv", "w", newline="") as fh:
                w = csv.writer(fh)
                w.writerow(["t", "rms", "local_tempo_bpm", "pulse_clarity", "chroma_entropy", "tonal_clarity", "hcdf",
                            "centroid", "flatness", "harmonic_ratio", "register_midi", "register_spread", "timbre_novelty"]
                           + [f"chroma_{n}" for n in tcm.KEY_NAMES])
                for i in range(len(tc["t"])):
                    w.writerow([tc["t"][i], tc["rms"][i], tc["local_tempo"][i], tc["pulse_clarity"][i], tc["chroma_entropy"][i],
                                tc["tonal_clarity"][i], tc["hcdf"][i], tc["centroid"][i], tc["flatness"][i], tc["harmonic_ratio"][i],
                                tc["register_midi"][i], tc["register_spread"][i], tc["timbre_novelty"][i]] + list(tc["chroma"][:, i]))
            with open(out / f"{stem}_keys.csv", "w", newline="") as fh:
                w = csv.writer(fh); w.writerow(["t", "key", "r"]); w.writerows(tc["keys"])
            tcm.timecourse_figures(tc, out, prefix=f"{stem}_", title=stem)
            print(f"{stem}: {len(tc['t'])} s, keys {len(tc['keys'])} windows -> {out}")
        return

    # segment runs before the collection is opened: a folder of camera
    # files holds no audio files at all, and open_collection would refuse
    # it. Its output folder is where a collection then comes from.
    if args.verb == "segment":
        from . import concert
        from .io import list_recordings, recording_start_time
        root = Path(args.folder).expanduser().resolve()
        out = (Path(args.out) if args.out else root / "analysis")
        out = out.expanduser().resolve()
        paths = list_recordings(root, exclude=[out])
        manifest = concert.split_recording(paths, out,
                                           min_song_s=args.min_song,
                                           min_gap_s=args.min_gap)
        songs = json.loads(manifest.read_text())

        # what the recording was doing all evening, songs included
        from . import figures as afig
        rmap = concert.map_regions(paths, songs=songs, method=args.method, device=args.device)
        (out / "regions.json").write_text(json.dumps(rmap["spans"], indent=1))
        if args.setlist:
            from . import setlist as sl
            acts = sl.load_setlist(args.setlist)
            pieces = [{"id": f"song-{s['index']}", "intro": None} for s in songs]
            al = sl.align_setlist(pieces, acts)          # no transcripts here: running order decides
            for s in songs:
                j = al["assignments"][f"song-{s['index']}"]
                s["setlist"] = None if j is None else {**acts[j], "title": sl.act_title(acts[j]),
                                                         "match": al["how"][f"song-{s['index']}"]}
            (out / "setlist.json").write_text(json.dumps(
                {"acts": acts, "assignments": al["assignments"], "how": al["how"],
                 "not_detected": [acts[j] for j in al["not_detected"]]}, indent=1, ensure_ascii=False))
            manifest.write_text(json.dumps(songs, indent=1, ensure_ascii=False))
        afig.concert_timeline(rmap["spans"], rmap["total_s"],
                              out / "timeline.png", width_px=args.width,
                              title=root.name, level=rmap["level_db"])
        concert.export_regions(paths, out / "other", rmap["spans"],
                               start_time=recording_start_time(paths[0]))
        tally = {}
        for sp in rmap["spans"]:
            tally[sp["label"]] = tally.get(sp["label"], 0.0) + sp["duration_s"]

        for s in songs:
            t = int(s["start_s"])
            across = (f" across {len(s['parts'])} files"
                      if len(s["parts"]) > 1 else "")
            print(f"{s['index']:2d}. {t // 60:3d}:{t % 60:02d} "
                  f"{s['duration_s'] / 60:5.1f} min  {s['file']}{across}")
        print(f"{len(songs)} songs from {len(paths)} recording(s) → "
              f"{manifest.parent / 'songs'}")
        print("regions: " + ", ".join(
            f"{k} {v / 60:.1f} min" for k, v in sorted(
                tally.items(), key=lambda kv: -kv[1])))
        print(f"{out / 'timeline.png'}")
        return

    coll = open_collection(args.folder)
    out = _out(args, coll)

    if args.verb == "sonic":
        from . import sonic
        print(sonic.export_collection(coll, out, workers=args.workers))
        return

    if args.verb == "poster":
        from . import thumbnails
        pstyle = "vinyl" if args.style == "vinyl" else "barcode"
        print(thumbnails.poster(coll, out, workers=args.workers,
                                style=pstyle))
        return

    if args.verb == "thumbnails":
        from . import thumbnails
        notes = {}
        fpath = out / "features.json"
        if fpath.exists():
            notes = thumbnails.notes_from_features(
                features.load_features(fpath))
        print(thumbnails.render_collection(coll, out, notes=notes,
                                           workers=args.workers,
                                           style=args.style))
        return

    if args.verb == "figures":
        from . import figures as afig
        from .io import load
        fdir = out / "figures"
        for t in coll.tracks:
            y, sr = load(t, duration=args.duration)
            stem = f"{t.album.replace('/', '_')}_{t.title}".lstrip("._")
            afig.chromagram_plot(y, sr, fdir / f"{stem} chromagram.png",
                                 width_px=args.width, title=t.title)
            afig.tempogram_plot(y, sr, fdir / f"{stem} tempogram.png",
                                width_px=args.width, title=t.title)
            print(f"[{t.album}] {t.title}", flush=True)
        print(fdir)
        return

    if args.verb == "pdf":
        from . import pdfreport
        print(pdfreport.build(coll, out, workers=args.workers,
                              duration=args.duration))
        return

    if args.verb == "probe":
        for a in coll.albums:
            mins = "?"
            print(f"{a.name}: {len(a.tracks)} tracks")
            for t in a.tracks[:50]:
                print(f"  {t.title}")
        print(f"total: {len(coll.tracks)} tracks in {len(coll.albums)} albums")
        return

    fpath = features.extract_collection(coll, out, workers=args.workers,
                                        duration=args.duration)
    feats = features.load_features(fpath)

    if args.verb == "extract":
        print(f"{len(feats)} tracks → {fpath}")
    elif args.verb == "fingerprint":
        from . import figures
        stats = corpus.album_stats(feats)
        figures.fingerprints(stats, out / "fingerprints.png",
                             title=coll.root.name)
        (out / "album_stats.json").write_text(json.dumps(stats, indent=1))
        print(out / "fingerprints.png")
    elif args.verb == "landscape":
        from . import figures
        land = corpus.landscape(feats)
        figures.landscape_plot(feats, land, out / "landscape.png")
        sim = corpus.similarity(feats)
        figures.affinity_plot(sim["affinity"], out / "affinity.png")
        print(out / "landscape.png")
    elif args.verb == "categorize":
        cats = categorize.cluster(feats, k=args.k)
        (out / "categories.json").write_text(json.dumps(cats, indent=1))
        for i, c in enumerate(cats["clusters"]):
            sig = ", ".join(f"{k} {v:+.1f}" for k, v in c["signature"].items())
            print(f"category {i + 1} ({c['size']}): {sig}")
    elif args.verb == "report":
        print(report.run(coll, out, workers=args.workers,
                         duration=args.duration, k=args.k))


if __name__ == "__main__":
    main()
