# llm-to-voice

A native C/C++ library that turns a prompt into a spoken answer, fully offline. It streams the LLM's reply as text and as voice (mono float PCM, 24 kHz) at the same time, so playback starts after the first (length-configurable) segment instead of after the whole answer.

Built on [llama.cpp](https://github.com/ggml-org/llama.cpp) (Qwen3 LLM) and [qwentts.cpp](https://github.com/ServeurpersoCom/qwentts.cpp) (Qwen3-TTS VoiceDesign and Base), sharing a single ggml runtime and GPU context. Everything ships as one self-contained shared library with a small C API that any language or engine with a C FFI can load, e.g. to give interactive characters a reactive voice.

## Features

- **Streaming pipeline:** LLM → segmenter → TTS on separate threads; poll text and audio independently.
- **Voice design:** describe the speaker in plain language ("a mature woman with a warm voice…") and fix it with a seed.
- **Voice cloning:** clone a speaker from a WAV sample and its transcript.
- **Speakable segments:** the segmenter drops `<think>` blocks and emoji, splits on sentence ends (aware of abbreviations, initials, numbers and list markers) and merges short sentences for more natural TTS.
- **Text-only tags:** `{{name}}` tags in the LLM output are returned as text but never spoken, e.g. to trigger animations.
- **One library, one ggml:** llama.cpp and qwentts.cpp are linked statically into `llmvoice` (`llmvoice.so` / `.dll` / `.dylib`), which exports only the `llmvoice*` C functions.
- **Cancellable:** `llmvoiceCancel` stops every stage, e.g. when the user interrupts.

## Getting started

Download a release or build from source. Either way, the [models](#models) are a separate download (4 GB).

### Download

[Releases](https://github.com/janwilch/llm-to-voice/releases) from v1.3.0 on contain the library, `llmvoice.h` and the REPL:

| Zip | Runs on |
|---|---|
| `llmvoice-linux-release` | CPU; x86-64 with AVX2, glibc ≥ 2.39 and libstdc++ ≥ 14 (e.g. Ubuntu 24.04) |
| `llmvoice-windows-release` | CPU; x86-64 with AVX2 |
| `llmvoice-*-release-vulkan` | as above, plus GPU; requires the Vulkan loader (Ubuntu: `libvulkan1`, Windows: part of the GPU driver) |

Unpack, download the models into the same folder and [run](#run) `./llmvoice_cpp` there.

### Build requirements

- CMake ≥ 3.20, Ninja, Git
- C++23 compiler (the presets use Clang) with a standard library that has `<print>`, e.g. libstdc++ ≥ 14
- Disk space: 4 GB for the models, 1 GB for the build

Ubuntu 24.04:

```sh
sudo apt-get install git curl cmake ninja-build clang g++-14      # g++-14 provides libstdc++ 14, also for Clang
sudo apt-get install libvulkan-dev glslc spirv-headers            # release-vulkan only
```

Windows ([MSYS2](https://www.msys2.org/) CLANG64 shell, also for the steps below):

```sh
pacman -S git mingw-w64-clang-x86_64-{clang,cmake,ninja}
pacman -S mingw-w64-clang-x86_64-{vulkan-headers,vulkan-loader,shaderc,spirv-headers}   # release-vulkan only
```

### Models

From the repo root, or the folder of the unpacked release:

```sh
curl -fL --create-dirs -o models/Qwen3-4B-GGUF/Qwen3-4B-Q4_K_M.gguf https://huggingface.co/Qwen/Qwen3-4B-GGUF/resolve/main/Qwen3-4B-Q4_K_M.gguf
curl -fL --create-dirs -o models/Qwen3-TTS-GGUF/qwen-tokenizer-12hz-Q4_K_M.gguf https://huggingface.co/Serveurperso/Qwen3-TTS-GGUF/resolve/main/qwen-tokenizer-12hz-Q4_K_M.gguf
curl -fL --create-dirs -o models/Qwen3-TTS-GGUF/qwen-talker-1.7b-voicedesign-Q4_K_M.gguf https://huggingface.co/Serveurperso/Qwen3-TTS-GGUF/resolve/main/qwen-talker-1.7b-voicedesign-Q4_K_M.gguf
```

Voice cloning only (1.2 GB):

```sh
curl -fL --create-dirs -o models/Qwen3-TTS-GGUF/qwen-talker-1.7b-base-Q4_K_M.gguf https://huggingface.co/Serveurperso/Qwen3-TTS-GGUF/resolve/main/qwen-talker-1.7b-base-Q4_K_M.gguf
```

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
cpp/build/release/bin/llmvoice_cpp [models folder]   # default: models/ in the working directory
```

Chat REPL. Prompts for TTS mode and voice, then speaks replies on the default audio device. Logs: `out/llmvoice.log`.

| Command | Effect |
|---|---|
| `/tts-mode <off\|base\|voice-design>` | `voice-design`: describe a voice; `base`: clone a WAV (transcript optional, but improves fidelity); `off`: text only |
| `/save-voice <dir> [text]` | save the next reply (or speak `text`) as `sample.wav` + `transcript.txt`, to clone with `base` |
| `/add-system-message <msg>`, `/clear [system prompt]`, `/history` | manage the chat history |
| `/think <on\|off>` | reasoning before answering (off: faster first audio, lower answer quality) |
| `/segmenter <minSentence> <minSegment>` | how LLM output is split for TTS |

Ctrl+C cancels a reply; at the prompt it exits.

## Benchmark

```sh
scripts/bench.sh [llmvoice_cpp] [models folder]   # default: the release build and models/ in the repo
```

Speaks a fixed text and answers a fixed prompt with the real models; no audio device needed. Writes the results, the generated text and audio, and the logs to `out/bench/`. Windows: run it in the MSYS2 shell.

One run with the default models and the `release` preset (CPU only), on 4 threads of a 2.8 GHz Xeon cloud VM:

| | |
|---|---|
| Model load / warmup | 5.2 s / 43 s |
| LLM alone | 11.7 tokens/s, first token after 0.5 s |
| TTS alone | 2.8 s per second of audio |
| Pipeline: first audio | 5.5 s |
| Pipeline: LLM / TTS while both run | 0.6 tokens/s / 6.9 to 8.5 s per second of audio |
| Peak RAM (32k context) | 12.2 GB |

The sampling of the LLM is not seeded, so replies and the pipeline figures vary between runs.

## Usage

- API reference: [`cpp/src/llmvoice.h`](cpp/src/llmvoice.h)
- Threading, cancellation, chat history, FFI, errors: [`docs/integration.md`](docs/integration.md)

Minimal pipeline run (`playAudio` and `sleepMs` are placeholders):

```c
LlmvoiceConfig config = {
    .llmModelPath = "models/Qwen3-4B-GGUF/Qwen3-4B-Q4_K_M.gguf",
    .llmContextSize = 8192,
    .ttsTalkerPath = "models/Qwen3-TTS-GGUF/qwen-talker-1.7b-voicedesign-Q4_K_M.gguf",
    .ttsCodecPath = "models/Qwen3-TTS-GGUF/qwen-tokenizer-12hz-Q4_K_M.gguf",
    .ttsMode = 1,   // 0 = Base (cloning), 1 = VoiceDesign; must match the talker model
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
    size_t frames = llmvoicePollPcm(voice, pcm, 1024);           // mono float, 24 kHz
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

Voice cloning: `.ttsMode = 0`, the base talker and `llmvoiceCreateTtsBaseContext(voice, wavPath, transcriptPath)`. `/save-voice` in the REPL creates a sample.

## Contributing

Project layout, architecture and tests: [CONTRIBUTING.md](CONTRIBUTING.md).

## License

MIT, see [LICENSE](LICENSE). Third-party components and their licenses are listed in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md); the models are licensed under Apache-2.0.
