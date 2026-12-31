# Third-Party Notices & Attributions

Blood Whisperer builds on the generous open-source and public-domain work of the following creators and projects:

## Kenney Audio Assets (`assets/sounds/low-bong-*.wav`)
Bundled start, stop, and error chime audio files are adapted (trimmed/pitched WAV exports) from audio assets created by **Kenney** (`https://kenney.nl`), released under the **Creative Commons Zero (CC0 1.0 Universal)** Public Domain Dedication (`https://creativecommons.org/publicdomain/zero/1.0/`).

## hyprwhspr (`PillVisualization` & `AutoGain` design)
The monochrome pill visualizer geometry, 13-bar layout, `AutoGain` envelope, processing wave,
error blink, and checkmark success morph animation in `native/pill_osd.c` are ported from
`goodroot/hyprwhspr` (`https://github.com/goodroot/hyprwhspr`):

```
MIT License

Copyright (c) 2025 goodroot

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## Cohere Labs (`Cohere Transcribe 2.0`)
`native/cohere_cuda.cu` and `src/backend_cohere.blood` implement an independent native CUDA/Blood forward pass and mel/chunking pipeline compatible with Cohere Labs' open-weights Cohere Transcribe 2.0 (`CohereLabs/cohere-transcribe-2.0-nano` and `CohereLabs/cohere-transcribe-2.0`) architecture and audio feature-extraction conventions (`https://huggingface.co/CohereLabs`). No model weights or tokenizers are distributed in this repository; users download models directly from HuggingFace under Cohere Labs' model license.

## wlr-layer-shell-unstable-v1 (`native/protocols/wlr-layer-shell-*`)
Copyright © 2017 Drew DeVault. Licensed under the HPND "sell" variant (full notice preserved verbatim in `native/protocols/wlr-layer-shell-unstable-v1.xml` and generated files).

## Wayland xdg-shell (`native/protocols/xdg-shell-*`)
Copyright © 2008-2013 Kristian Høgsberg, Rafael Antognolli, David Edmundson, Jonas Ådahl, Mike Blumenkrantz, and Wayland contributors. Licensed under the MIT / Expat license (full notice preserved verbatim in `native/protocols/xdg-shell-client-protocol.h` and `xdg-shell-protocol.c`).
