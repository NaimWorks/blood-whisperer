# Blood Whisperer

A minimal, hyper-optimized, native **Blood + CUDA + Wayland** speech-to-text dictation daemon for Linux.

Blood Whisperer keeps your speech model hot in VRAM (**0 ms reload wait**) without Python, PyTorch, cuBLAS/cuBLASLt, or GTK. Inference is isolated behind a pluggable backend interface so new models can be added without touching the daemon, visualizer, audio pipeline, or text injector.

## Benchmarks

![Blood Whisperer vs. hyprwhspr: 2x to 6.5x faster at every length tested from 3 seconds to 2 minutes, 10x less RAM (1,048 MB to 105 MB), 3.1x less VRAM (1,901 MiB to 612 MiB), and a 2 MB install instead of 6.2 GB.](assets/benchmarks.png)

<details>
<summary>How this was measured</summary>

- RTX 3060 Ti, Arch Linux, Cohere Transcribe 2.0 Nano. Blood Whisperer in its default `int8` mode against `hyprwhspr` 1.63.1 (PyTorch, BF16).
- Recorded speech, with nothing else running and the GPU idle for 8 seconds before each clip. Times are medians of 4 to 6 runs per length, except 1 to 2 runs at 1 and 2 minutes (4 and 2 for `hyprwhspr`).
- Blood Whisperer was timed through the full app, with clips played into it in real time. `hyprwhspr` was timed through its own backend code. Neither includes pasting.
- `hyprwhspr` memory was measured in normal use after about a day, counting compressed swap at its compressed size. It is lower right after a restart.
- About 84 MB of Blood Whisperer's RAM is the NVIDIA driver. Idle CPU is about 0.3% for both.
- Transcribing an existing audio file longer than 30 seconds does not get the live dictation speedup.

</details>

## What's Included

- **Instant CUDA inference** — Zero-cuBLAS Ampere BF16 WMMA Tensor Core engine for **Cohere Transcribe 2.0** (`2.0-nano` and `2.0` full) with on-the-fly per-row `W8A16` INT8 quantization and automatic >30s energy-valley chunking.
- **Ready when you stop talking** — Holds the GPU at full clocks while you record, and transcribes finished parts of long recordings before you stop.
- **Zero-VRAM pill visualizer** — Native Wayland `wlr-layer-shell` SHM monochrome pill (13 bars, AutoGain, processing wave, checkmark morph; disables cleanly on compositors without `wlr-layer-shell` such as GNOME).
- **Zero-`/tmp` audio capture** — Streams 16 kHz mono PCM from `pw-record --raw` (PipeWire ≥ 1.4) with automatic `parec --raw` fallback for older PipeWire and PulseAudio (5-minute cap per recording).
- **Silence & hallucination protection** — 20 ms frame RMS gate filters accidental taps and keyboard clicks before waking the GPU, plus `<|nospeech|>` and configurable `hallucination_markers`.
- **Clean Wayland paste & post-processing** — `word_overrides` (longest-phrase-first, case-insensitive, word-boundary), clipboard paste with automatic `Ctrl+Shift+V` terminal detection on Hyprland & Niri, automatic prior-clipboard restore (up to 256 KB), bundled CC0 chimes, optional Equibop push-to-mute, and privacy-first logging (`log_transcripts: false`).

**Intentionally omitted:** X11 support, a built-in `/dev/input` evdev hotkey daemon (use your compositor's keybinds), LLM rewrite passes, app audio ducking, and extra OSD themes.

## Quick Start

### 1. Prerequisites
- [Blood](https://blood-lang.org) `0.0.26`
- C11 compiler (`gcc` / `clang`) + `wayland-client` dev headers (`wayland`, `libwayland-dev`, or `wayland-devel`)
- NVIDIA CUDA toolkit (`nvcc`) + **Ampere or newer NVIDIA GPU (`sm_80+`, RTX 30/40/50)**
- Runtime tools: `pw-record` (or `parec`), `wl-clipboard`, `wtype` (or `ydotool`), `paplay` / `pw-play` (optional chimes), `hf` CLI for downloading models

### 2. Build & Install
```bash
# Build the native CUDA plugin (auto-detects GPU sm_XX + PTX; or set CUDA_ARCH=all)
./native/build_native.sh

# Check, test, and build the binary
blood check && blood test
mkdir -p out
blood build --opt s -o out/blood-whisperer
cp native/lib/libcohere_cuda.so out/

# Symlink onto PATH (keeps bundled chimes & .so auto-discoverable)
mkdir -p ~/.local/bin
ln -sf "$(pwd)/out/blood-whisperer" ~/.local/bin/blood-whisperer
```

### 3. Download a Model & Create Config
```bash
blood-whisperer init

hf download CohereLabs/cohere-transcribe-2.0-nano \
  --local-dir ~/.local/share/blood-whisperer-models/cohere-transcribe-2.0-nano
```
*(No model weights are shipped in this repo. `$HF_HUB_CACHE`, `$HF_HOME/hub`, `~/.cache/huggingface/hub`, and `~/.local/share/hyprwhspr-models` are also auto-detected.)*

### 4. Start the Daemon & Bind a Key
```bash
# Run directly, or install the systemd user service:
mkdir -p ~/.config/systemd/user
cp contrib/blood-whisperer.service ~/.config/systemd/user/
systemctl --user daemon-reload
systemctl --user enable --now blood-whisperer.service
```
*(If your compositor doesn't activate `graphical-session.target`, either run `systemctl --user import-environment WAYLAND_DISPLAY HYPRLAND_INSTANCE_SIGNATURE NIRI_SOCKET` at session start or launch `blood-whisperer daemon` via `exec-once`.)*

Bind a toggle hotkey in your compositor:
```ini
# Hyprland
bind = , Page_Up, exec, ~/.local/bin/blood-whisperer record toggle

# Sway
bindsym Prior exec ~/.local/bin/blood-whisperer record toggle
```

## CLI

```bash
blood-whisperer init [--force]       # Create ~/.config/blood-whisperer/config.json
blood-whisperer daemon               # Start resident dictation daemon
blood-whisperer record toggle        # Toggle recording (start / stop + transcribe + paste)
blood-whisperer record start|stop    # Explicit start or stop
blood-whisperer transcribe <wav>     # Transcribe a WAV file (reuses hot daemon if running)
blood-whisperer status               # Show live daemon status JSON
blood-whisperer models               # List backends & locally cached models
blood-whisperer quit                 # Shut down running daemon
```

## Configuration

Read from `~/.config/blood-whisperer/config.json` (with automatic fallback to `~/.config/hyprwhspr/config.json`). See [contrib/config.example.json](contrib/config.example.json) for a full template.

<details>
<summary>All 22 configuration options</summary>

| Key | Default | Description |
|---|---|---|
| `transcription_backend` | `"cohere-transcribe"` | Active backend (`cohere-transcribe` ready; `whisper-cpp`, `parakeet`, `onnx`, `remote` planned) |
| `cohere_transcribe_model` | `"2.0-nano"` | `"2.0-nano"`, `"2.0"`, `"Org/Repo"`, or a local model directory path |
| `model` | `""` | Generic model override (takes precedence for matching backends) |
| `cohere_transcribe_mode` | `"clean"` | `"clean"` or `"verbatim"` |
| `quant` | `"int8"` | `"int8"` (on-the-fly `W8A16`, ~576–612 MiB VRAM) or `"bf16"` (~978 MiB VRAM) |
| `language` | `"en"` | ISO code (`"en"`, `"es"`, `"fr"`, `"de"`, `"ja"`, …) or `"auto"` |
| `mic_osd_style` | `"pill"` | `"pill"` or `"none"` |
| `inject_method` | `"auto"` | `"auto"` (paste → `wtype` → `ydotool` → `wl-copy`), `"paste"`, `"wtype"`, `"ydotool"`, or `"clipboard"` |
| `restore_clipboard` | `true` | Restores prior text clipboard (up to 256 KB) 150 ms after pasting |
| `mute_equibop` | `false` | Optional Equibop push-to-mute via `$XDG_RUNTIME_DIR/equibop.sock` |
| `log_transcripts` | `false` | Keeps dictated text out of stderr / systemd journal when `false` |
| `keep_gpu_awake` | `true` | Holds the GPU at full clocks while you record (about 40 W extra on an RTX 3060 Ti) so transcription starts instantly; does nothing if the GPU is already busy |
| `min_audio_ms` | `350` | Minimum clip length before running inference |
| `silence_rms_threshold` | `0.006` | Per-20ms-frame RMS gate |
| `min_speech_ms` | `80` | Minimum active audio above gate (filters isolated keyboard clicks) |
| `start_sound_path` | `""` | `""` / `"default"` uses bundled CC0 Kenney chime, `"none"` disables, or custom path |
| `stop_sound_path` | `""` | Same as above (stop chime) |
| `error_sound_path` | `""` | Same as above (error chime) |
| `word_overrides` | `{}` | Case-insensitive, word-boundary, longest-phrase-first replacements |
| `hallucination_markers` | `[...]` | Extra exact normalized phrases to discard |
| `model_cache_dir` | `""` | Optional extra model cache root directory |
| `backend_lib_path` | `""` | Optional explicit path to native backend `.so` |

</details>

## Adding a New ASR Backend

1. Build your engine as a shared library (for reference, `libcohere_cuda.so` exports `bw_cohere_load_ex(path, use_int8)`, `bw_cohere_transcribe_chunk(...)`, and `bw_cohere_free(handle)`), or implement a pure-Blood HTTP client.
2. Add its `dlopen` wrapper in `native/bw_shim.c` and register symbols in `package.blood` + `src/ffi.blood`.
3. Add a variant to `BackendKind` / `LoadedBackend` in `src/backend.blood` and create `src/backend_<name>.blood` implementing `load`, `transcribe`, and `unload`.

## Credits & Attribution

Huge thanks to the creators and projects that made Blood Whisperer possible — see [LICENSE](LICENSE) and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md):

- **[Kenney](https://kenney.nl)** — Bundled chime audio (`assets/sounds/low-bong-*.wav`), **CC0 1.0 Public Domain**.
- **[goodroot / hyprwhspr](https://github.com/goodroot/hyprwhspr)** — Workflow inspiration and the monochrome `PillVisualization` & `AutoGain` design ported into `native/pill_osd.c` (**MIT License**, Copyright (c) 2025 goodroot).
- **[Cohere Labs](https://huggingface.co/CohereLabs)** — Open-weights Cohere Transcribe 2.0 Nano & Full models.
- **[Drew DeVault](https://gitlab.freedesktop.org/wlroots/wlr-protocols)** — `wlr-layer-shell-unstable-v1` protocol (`native/protocols/wlr-layer-shell-*`).
- **Kristian Høgsberg & Wayland contributors** — `xdg-shell` protocol (`native/protocols/xdg-shell-*`).
- **[Blood](https://blood-lang.org)**, **PipeWire**, **`wtype`**, and **`wl-clipboard`** — The native toolchain and Linux Wayland/audio ecosystem powering this project.

## License

MIT — see [LICENSE](LICENSE).
