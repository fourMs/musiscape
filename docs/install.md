# Install

```bash
pip install musiscape
```

This pulls in the scientific stack (numpy, scipy, librosa, soundfile,
matplotlib) and [micromotion](https://github.com/fourMs/micromotion), which
provides the circular statistics. The Schaeffer proxies live in musiscape's
own `music` module.

MP3 decoding uses librosa's backends. On Linux, install `ffmpeg`
system-wide for the widest codec coverage. WAV, FLAC and OGG work
out of the box via libsndfile.

Optional extras:

```bash
pip install "musiscape[tags]"        # mutagen, for metadata-tag support (planned)
pip install "musiscape[transcribe]"  # piano_transcription_inference and torch, for piano transcription
pip install "musiscape[tagging]"     # ambiscape[ml], for concert segmentation with PANNs
pip install "musiscape[qa]"          # duckdb and mcp, for the collection database and its MCP server
pip install "musiscape[embed]"       # torch and transformers, for CLAP search by sound and by words
pip install "musiscape[map]"         # scikit-learn and duckdb, for the 2-D map of a collection
```

## Development install

```bash
git clone https://github.com/fourMs/musiscape
cd musiscape
pip install -e .
pytest tests/
```
