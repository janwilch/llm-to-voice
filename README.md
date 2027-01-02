# llm-to-voice

A native C/C++ library that turns a prompt into a spoken answer, fully offline. It streams the LLM's reply as text and as voice (mono float PCM, 48 kHz) at the same time, so playback starts after the first (length-configurable) segment instead of after the whole answer.

Built on [llama.cpp](https://github.com/ggml-org/llama.cpp), for both the LLM ([Qwen3](https://huggingface.co/Qwen/Qwen3-4B-GGUF) by default) and the voice ([VoxCPM2](https://huggingface.co/openbmb/VoxCPM2) by default). Everything ships as one self-contained shared library with a small C API that any language or engine with a C FFI can load, e.g. to give interactive characters a reactive voice.

## Features

- **Streaming pipeline:** LLM → segmenter → TTS on separate threads; poll text and audio independently, and optionally the reasoning.
- **Voice design:** describe the speaker in plain language ("a mature woman with a warm voice…") and fix it with a seed.
- **Voice cloning:** clone a speaker from a WAV sample.
- **Exchangeable models:** other GGUF models for the LLM and the voice only need other file paths.
- **Speakable segments:** the segmenter drops emoji, splits on sentence ends (aware of abbreviations, initials, numbers and list markers) and merges short sentences for more natural TTS.
- **Text-only tags:** `{{name}}` tags in the LLM output are returned as text but never spoken, e.g. to trigger animations.
- **One library:** llama.cpp is linked statically into `llmvoice` (`llmvoice.so` / `.dll` / `.dylib`), which exports only the `llmvoice*` C functions.
- **Cancellable:** `llmvoiceCancel` stops every stage, e.g. when the user interrupts.

## Getting started

Download a release or build from source. Either way, the [models](#models) are a separate download (6 GB).

### Download

[Releases](https://github.com/janwilch/llm-to-voice/releases) from v1.3.0 on contain the library, `llmvoice.h` and the REPL:

| Zip | Runs on |
|---|---|
| `llmvoice-linux-release` | CPU; x86-64 with AVX2, glibc ≥ 2.39 and libstdc++ ≥ 14 (e.g. Ubuntu 24.04) |
| `llmvoice-windows-release` | CPU; x86-64 with AVX2 |
| `llmvoice-*-release-vulkan` | as above, plus GPU; requires the Vulkan loader (Ubuntu: `libvulkan1`, Windows: part of the GPU driver) |

Unpack, download the models into the same folder and [run](#run) `./llmvoice_cpp` there.

### Build requirements

- CMake ≥ 3.20 (`release-vulkan`: ≥ 3.22.1), Ninja, Git
- C++23 compiler (the presets use Clang) with a standard library that has `<print>`, e.g. libstdc++ ≥ 14
- Disk space: 6 GB for the models, 1 GB for the build

Ubuntu 24.04:

```sh
sudo apt-get install git curl cmake ninja-build clang g++-14      # g++-14 provides libstdc++ 14, also for Clang
sudo apt-get install libvulkan-dev python3                        # release-vulkan only
```

Windows ([MSYS2](https://www.msys2.org/) CLANG64 shell, also for the steps below):

```sh
pacman -S git mingw-w64-clang-x86_64-{clang,cmake,ninja}
pacman -S mingw-w64-clang-x86_64-{vulkan-headers,vulkan-loader,python}   # release-vulkan only
```

### Models

From the repo root, or the folder of the unpacked release:

```sh
curl -fL --create-dirs -o models/Qwen3-4B-GGUF/Qwen3-4B-Q4_K_M.gguf https://huggingface.co/Qwen/Qwen3-4B-GGUF/resolve/main/Qwen3-4B-Q4_K_M.gguf
curl -fL --create-dirs -o models/VoxCPM2-GGUF/VoxCPM2-Q8_0.gguf https://huggingface.co/ggml-org/VoxCPM2-GGUF/resolve/main/VoxCPM2-Q8_0.gguf
curl -fL --create-dirs -o models/VoxCPM2-GGUF/mmproj-VoxCPM2-BF16.gguf https://huggingface.co/ggml-org/VoxCPM2-GGUF/resolve/main/mmproj-VoxCPM2-BF16.gguf
```

Other LLMs: `.llmModelPath` accepts any chat GGUF supported by llama.cpp, see [LLM](docs/integration.md#llm). Other voices: `.ttsTalkerPath` and `.ttsCodecPath` accept text-to-speech models supported by llama.cpp, see [TTS models](docs/integration.md#tts-models).

### Build

```sh
cd cpp
cmake --preset release          # or: debug, release-vulkan (GPU)
cmake --build --preset release
ctest --test-dir build/release  # optional
cd ..
```

Output: `cpp/build/<preset>/bin/`. The Windows binaries do not depend on MSYS2 DLLs; `release-vulkan` requires `vulkan-1.dll` from the GPU driver.

### Run

```sh
cpp/build/release/bin/llmvoice_cpp [models folder] [--tts <model.gguf> <mmproj.gguf>]   # default: models/ in the working directory, VoxCPM2
```

Chat REPL. Prompts for TTS mode and voice, then speaks replies on the default audio device. Logs: `out/llmvoice.log`.

| Command | Effect |
|---|---|
| `/tts-mode <off\|default\|base\|voice-design>` | `voice-design`: describe a voice; `base`: clone a WAV (some TTS models clone better with a transcript or need one); `default`: the current voice, or the built-in one of the TTS model; `off`: text only |
| `/save-voice <dir> [text]` | save the next reply (or speak `text`) as `sample.wav` + `transcript.txt`, to clone with `base` |
| `/add-system-message <msg>`, `/clear [system prompt]`, `/history` | manage the chat history |
| `/think <on\|off>` | reasoning before answering (off: faster first audio, lower answer quality) |
| `/segmenter <minSentence> <minSegment>` | how LLM output is split for TTS |

Ctrl+C cancels a reply; at the prompt it exits.

## Benchmark

```sh
scripts/bench.sh [llmvoice_cpp] [models folder] [--tts <model.gguf> <mmproj.gguf>]   # default: the release build and models/ in the repo
```

Speaks a fixed text and answers a fixed prompt with the real models; no audio device needed. Writes the results, the generated text and audio, and the logs to `out/bench/`. Windows: run it in the MSYS2 shell. For TTS models without voice design, set `VOICE=sample.wav` to clone a voice, or `VOICE=default` for the built-in one.

The sampling of the LLM is not seeded, so replies and results vary between runs.

## Usage

- API reference: [`cpp/src/llmvoice.h`](cpp/src/llmvoice.h)
- Threading, cancellation, chat history, FFI, errors: [`docs/integration.md`](docs/integration.md)

Minimal pipeline run (`playAudio` and `sleepMs` are placeholders):

```c
LlmvoiceConfig config = {
    .llmModelPath = "models/Qwen3-4B-GGUF/Qwen3-4B-Q4_K_M.gguf",
    .llmContextSize = 8192,
    .ttsTalkerPath = "models/VoxCPM2-GGUF/VoxCPM2-Q8_0.gguf",
    .ttsCodecPath = "models/VoxCPM2-GGUF/mmproj-VoxCPM2-BF16.gguf",
};

LlmvoiceHandle* voice = llmvoiceCreate(&config);

if (voice == NULL
    || llmvoiceCreateLlmContext(voice, "You are a friendly lighthouse keeper.") != 0
    || llmvoiceCreateTtsVoiceDesignContext(voice, 42, "An old man with a deep, calm voice.") != 0
    || llmvoiceWarmup(voice) != 0   // needs the voice
    || llmvoiceSubmitPipeline(voice, "Hello! Who are you?", true, 1024) != 0) {   // noThink, maxTokens
    fprintf(stderr, "%s\n", llmvoiceLastError());
    llmvoiceDestroy(voice);
    return 1;
}

char text[256];
float pcm[1024];
while (!llmvoiceIsDone(voice)) {
    size_t frames = llmvoicePollPcm(voice, pcm, 1024);           // mono float, 48 kHz
    size_t bytes = llmvoicePollText(voice, text, sizeof text);   // UTF-8, not NUL-terminated
    playAudio(pcm, frames);
    fwrite(text, 1, bytes, stdout);
    if (frames == 0 && bytes == 0) {
        sleepMs(5);   // polling is non-blocking
    }
}
if (llmvoiceLastError()[0] != '\0') {   // set by llmvoiceIsDone if a stage failed
    fprintf(stderr, "%s\n", llmvoiceLastError());
}

llmvoiceDestroy(voice);
```

Voice cloning: `llmvoiceCreateTtsBaseContext(voice, wavPath, transcriptPath)` instead of `llmvoiceCreateTtsVoiceDesignContext`. `/save-voice` in the REPL creates a sample.

## Contributing

Project layout, architecture and tests: [CONTRIBUTING.md](CONTRIBUTING.md).

## License

MIT, see [LICENSE](LICENSE). Third-party components and their licenses are listed in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md); the models are licensed under Apache-2.0.
