# musiscape

[![CI](https://github.com/fourMs/musiscape/actions/workflows/ci.yml/badge.svg)](https://github.com/fourMs/musiscape/actions/workflows/ci.yml)
[![docs](https://github.com/fourMs/musiscape/actions/workflows/docs.yml/badge.svg)](https://fourms.github.io/musiscape/)
[![PyPI version](https://img.shields.io/pypi/v/musiscape)](https://pypi.org/project/musiscape/)
[![Python](https://img.shields.io/pypi/pyversions/musiscape.svg)](https://pypi.org/project/musiscape/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.21964192.svg)](https://doi.org/10.5281/zenodo.21964192)

![A collage of musiscape outputs: mel spectrogram, chromagram and piano-roll transcription of a piano recording, a tempogram, a self-similarity matrix, a keyscape and spiral and tonnetz views](docs/img/musiscape_readme.png)

A Python toolbox for analysing large music collections and long music
recordings.

Given a folder of audio files, where a subfolder counts as an album, it
renders figures, tables and thumbnails that compare many tracks at a glance:
albums, similarity, outliers, categories. Given a concert recording, it first
finds the songs inside it, so the same tools apply to a live set.

## Install

```bash
pip install musiscape
```

## Quickstart

```bash
musiscape report ~/Music/my-collection
musiscape segment ~/video/concert -o ~/video/concert/analysis   # the songs in a live recording
```

`report` writes `analysis/README.md` next to the music: an album table, a similarity landscape,
self-explaining categories and the corpus extremes. It is meant for overviews, to be combined with
listening.

## Learn more

- [Documentation](https://fourms.github.io/musiscape/): guides, the command line, a gallery of the
  visualisation styles, and the API reference
- [Wiki](https://github.com/fourMs/musiscape/wiki): methodology and caveats, questions to a
  collection, concerts, a case study, and development notes

## Citing and licence

Jensenius, A. R. (2026). *musiscape: A Python toolbox for analysing large music collections and
long music recordings* [Computer software]. Zenodo. https://doi.org/10.5281/zenodo.21964192.
`CITATION.cff` has the same in machine-readable form.

MIT licence. Developed in the [AMBIENT](https://www.uio.no/ritmo/english/projects/ambient/)
project at [RITMO](https://www.uio.no/ritmo/english/), University of Oslo.
