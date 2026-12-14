# musiscape

A Python toolbox for analysing large music collections and long music
recordings.

![A collage of musiscape outputs: mel spectrogram, chromagram and piano-roll transcription of a piano recording, a tempogram, a self-similarity matrix, a keyscape and spiral and tonnetz views](img/musiscape_readme.png)

Most tools answer the question *"what is this track?"*. musiscape
answers two others. For a collection, it shows how albums differ, which
tracks resemble which, how internally consistent an album is, where the
outliers lie, and what categories the corpus falls into. For a long
recording such as a concert, it finds the songs inside it first, so the same
tools apply to a live set. Every number it reports carries a musical name.

![album fingerprints](img/fingerprints.png)

## What it does

- Fingerprints: per-album profiles of note density, brightness,
  inharmonic texture, dynamics, pulse clarity and pitch-class entropy.
- Landscape: every track as a point in a PCA of the standardised
  features, plus an album-affinity matrix and internal-consistency scores.
- Categories: k-means clusters that describe themselves through signed
  feature z-scores ("sparse, dark, drone-like", not "cluster 3").
- Thumbnails: 17 per-track visual card styles, from spectrograms
  through Freesound-style waveforms, tonality vinyl discs, Sapp keyscapes
  and Shape-of-Song arcs, to Schaefferian TARTYP timelines and TARSOM
  morphology roses. See the [gallery](guide/thumbnails.md).
- Posters: the whole collection as stacked harmony barcodes or a grid
  of tonality discs.
- Sonic thumbnails: a ~12-second audio summary per track, plus one
  medley file per album, for browsing a collection by ear.
- Report: one command renders everything into a per-collection
  `README.md`.

## Honesty

Features are interpretable signal proxies, a deliberate trade against
embedding models: weaker raw similarity, but every axis can be argued about.
Key estimates correlate the mean chroma with Temperley's key profiles (indicative for drones).
Pulse clarity conflates slow tempo drift with rubato. Schaeffer classes are
corpus-calibrated proxies for aural categories. Treat a category or a card
as a draft for listening, not a verdict.


## Reusable parts

Parts of the toolbox that work on their own:

- the concert segmenter, which finds the songs inside a long recording, audio or video, and writes one file per song
- the per-track feature extractor and its `features.json` cache, which any collection-level analysis can read
- the album fingerprint bars and the PCA similarity landscape, as functions on a feature table
- the thumbnail and poster renderers, 17 card styles and two poster modes, for any set of audio files
- the PDF report builder, a summary table and a page of figures per track

## What it does not do

musiscape gives overviews of collections and is meant to be combined with listening. It does not go deep on a single track, which is better done with [librosa](https://librosa.org/) or the MIR Toolbox. It does not describe places, which is ambiscape's subject, and it is not real-time.

## The four toolboxes

Four packages from the [fourMs lab](https://github.com/fourMs) at the
University of Oslo, released separately on PyPI. The choice of package
follows from the data in hand:

| data in hand | package | output |
|---|---|---|
| a folder of music, or a concert recording | musiscape (this one) | many tracks and albums compared at a glance |
| a motion time series from a body (optical markers, an accelerometer, a respiration belt, a force plate) | [micromotion](https://github.com/fourMs/micromotion) | quantity of motion, posture, balance, and the band conventions the others follow |
| a video file, with or without its sound | [musicalgestures](https://github.com/fourMs/MGT-python) | motiongrams, videograms, motion analysis from ordinary video |
| a recording of a place (mono, stereo, binaural or ambisonic) | [ambiscape](https://github.com/fourMs/ambiscape) | the sonic ambience of that place: level, spectrum, space, rhythm, sources |

Where a measure appears in more than one package it has a single owner and a
single implementation, so the answer does not depend on which package was
called. Circular statistics belong to micromotion, and musiscape imports
pulse clarity, fifths-circle centres and the Rayleigh test from there; the
object-level TARTYP and TARSOM proxies live here, in `musiscape.music`. A test
in every package checks its numbers against the owner's and fails if they
diverge.

musiscape requires micromotion, which `pip` installs with it. ambiscape is
optional and comes with the `tagging` extra, which segments concerts with the
PANNs sound-event tagger. Both musiscape and ambiscape read audio. ambiscape is
about a place and its sonic ambience, musiscape about a collection of music.

## Citing

Jensenius, A. R. (2026). *musiscape: A Python toolbox for analysing large music collections and
long music recordings* [Computer software]. Zenodo. <https://doi.org/10.5281/zenodo.21964192>

That is the concept DOI and it always resolves to the newest version. Where the exact behaviour
matters, add the version used. Every release has its own DOI, listed on the Zenodo record.

An older concept DOI, https://doi.org/10.5281/zenodo.21948999, is frozen at 0.5.0, and later
releases are under the DOI above. Zenodo cannot merge two concepts, so both records exist and only
one of them advances.
