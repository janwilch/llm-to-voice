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

### Requirements

- CMake ≥ 3.20, Ninja, and a C++23 compiler (the presets use Clang) with a standard library that has `<print>`, e.g. libstdc++ ≥ 14
- Git (dependencies are fetched and patched at configure time)
- About 5 GB of disk space for the models

On Ubuntu 24.04 (for Windows, see [below](#running-on-windows)):

```sh
sudo apt-get install git cmake ninja-build clang g++-14            # g++-14 provides libstdc++ 14, also for Clang
sudo apt-get install libvulkan-dev glslc spirv-headers            # release-vulkan only
```

### Models

The models go into `models/` at the repo root:

| File | Source | Folder |
|---|---|---|
| `Qwen3-4B-Q4_K_M.gguf` | [Qwen/Qwen3-4B-GGUF](https://huggingface.co/Qwen/Qwen3-4B-GGUF) | `models/Qwen3-4B-GGUF/` |
| `qwen-talker-1.7b-base-Q4_K_M.gguf` (cloning), `qwen-talker-1.7b-voicedesign-Q4_K_M.gguf` (voice design), `qwen-tokenizer-12hz-Q4_K_M.gguf` | [Serveurperso/Qwen3-TTS-GGUF](https://huggingface.co/Serveurperso/Qwen3-TTS-GGUF) | `models/Qwen3-TTS-GGUF/` |

### Build

```sh
cd cpp
cmake --preset release          # or: debug, release-vulkan
cmake --build --preset release
ctest --test-dir build/release  # optional
```

The library and the CLI end up in `cpp/build/<preset>/bin/`.

### Try it

Run the chat REPL from the repo root: `cpp/build/release/bin/llmvoice_cpp`. It asks for a TTS mode and voice, then speaks every reply on the default audio device. Model logs go to `out/llmvoice.log`.

| Command | Effect |
|---|---|
| `/tts-mode <off\|base\|voice-design>` | `voice-design`: describe a voice; `base`: clone a WAV (transcript optional, but improves fidelity); `off`: text only |
| `/save-voice <dir> [text]` | save the next reply (or speak `text`) as `sample.wav` + `transcript.txt`, to clone with `base` |
| `/add-system-message <msg>`, `/clear [system prompt]`, `/history` | manage the chat history |
| `/think <on\|off>` | reasoning before answering (off: faster first audio, lower answer quality) |
| `/segmenter <minSentence> <minSegment>` | how LLM output is split for TTS |

Ctrl+C cancels a reply; at the prompt it exits.

## Usage

The whole API is in [`cpp/src/llmvoice.h`](cpp/src/llmvoice.h), including the rules for threads, call order and errors. A minimal pipeline run, where `playAudio` and `sleepMs` stand for your own code:

```c
LlmvoiceConfig config = {
    .llmModelPath = "models/Qwen3-4B-GGUF/Qwen3-4B-Q4_K_M.gguf",
    .llmContextSize = 8192,
    .ttsTalkerPath = "models/Qwen3-TTS-GGUF/qwen-talker-1.7b-voicedesign-Q4_K_M.gguf",
    .ttsCodecPath = "models/Qwen3-TTS-GGUF/qwen-tokenizer-12hz-Q4_K_M.gguf",
    .ttsMode = 1,   // 0 = Base (cloning), 1 = VoiceDesign; must match the talker model
};

LlmvoiceHandle* voice = llmvoiceCreate(&config);

// in this order: the warmup needs the voice, and discards what the LLM has already processed
if (voice == NULL
    || llmvoiceCreateTtsVoiceDesignContext(voice, 42, "An old man with a deep, calm voice.") != 0
    || llmvoiceWarmup(voice) != 0
    || llmvoiceCreateLlmContext(voice, "You are a friendly lighthouse keeper.") != 0
    || llmvoiceSubmitPipeline(voice, "Hello! Who are you?", true, 1024) != 0) {   // true = no reasoning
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
        sleepMs(5);   // polling does not wait for output
    }
}
if (llmvoiceLastError()[0] != '\0') {   // set by llmvoiceIsDone if a stage failed
    fprintf(stderr, "%s\n", llmvoiceLastError());
}

llmvoiceDestroy(voice);
```

To clone a voice instead, use `.ttsMode = 0`, the base talker and `llmvoiceCreateTtsBaseContext(voice, wavPath, transcriptPath)`. `/save-voice` in the REPL creates a suitable sample.

If an audio callback polls the PCM, it must not run while another thread submits, cancels or destroys. The [REPL](cpp/src/main.cpp) shows a working setup in `playbackCallback` and `turn`.

To continue a saved conversation, pass it to `llmvoiceCreateLlmContextWithHistory` as `{role, contentUtf8}` messages. `llmvoiceAddLlmMessage` appends one later, e.g. extra system information, without generating anything. Save the history with `llmvoiceGetLlmMessageCount` and `llmvoiceGetLlmMessage`.

Both outputs must be polled, or generation stalls. In the pipeline, a segment's text is released once the start of its audio has been polled, so text stays in sync with playback. `llmvoiceSubmitLlm` and `llmvoiceSubmitTts` run a single stage, and `llmvoiceSetSegmenterConfig` tunes how text is split before it is spoken.

## How it works

```
// before: llmvoiceCreate (TTS mode is fixed here)

llmvoiceCreateLlmContext(systemPrompt):    // fresh chat context
  ILlmBackend.createFreshContext(systemPrompt)   // ...WithHistory: followed by earlier messages
llmvoiceAddLlmMessage / llmvoiceGetLlmMessage:   // append to / read the history, no generation
llmvoiceCreateTtsBaseContext(wav, transcript) / llmvoiceCreateTtsVoiceDesignContext(seed, instruct):
  ITtsBackend.createBaseContext / createVoiceDesignContext  // speaker for following generations
llmvoiceWarmup
llmvoiceSetSegmenterConfig(minSentenceLength, minSegmentLength):  // from next submit on

llmvoiceSubmitPipeline(prompt):  // also SubmitLlm (LLM [+ segmenter]) and SubmitTts (TTS only)
  LLM THREAD:        ILlmBackend.synthesizeToQueue(prompt, llmTokenQueue)
  SEGMENTER THREAD:  llmTokenQueue -> cleaned segments (w/o <think>) -> segmentsToTtsQueue
  TTS THREAD:        for each segment:
                       segmentsOutQueue.push(segment, pcmOut.totalWritten)
                       ITtsBackend.synthesizeToBuffer(segment w/o {{tags}}, pcmOut)  // ring buffer

llmvoiceCancel:    cancel backends, close queues, join threads
llmvoicePollText:  RETURN bytes from segmentsOutQueue, once pcmOut.totalRead > the segment's start
llmvoicePollPcm:   RETURN frames from pcmOut
llmvoiceIsDone:    RETURN no thread running AND all outputs drained

// after: llmvoiceDestroy
```

## Project layout

```
cpp/
├── CMakeLists.txt      dependency setup (one shared ggml) and targets
├── patches/            patches applied to the fetched ggml and llama.cpp
├── src/
│   ├── llmvoice.h/.cpp public C API and pipeline orchestration
│   ├── llm/            LLM backend (llama.cpp)
│   ├── tts/            TTS backend (qwentts.cpp)
│   ├── segmenter/      text → speakable segments
│   ├── threading/      blocking queue, lock-free PCM ring buffer
│   ├── helpers/        file and enum helpers
│   └── main.cpp        CLI
└── tests/              Catch2 tests
```

## License

MIT, see [LICENSE](LICENSE). Third-party components and their licenses are listed in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md); the models are licensed under Apache-2.0.

## Running on Windows

Build with the [MSYS2](https://www.msys2.org/) **CLANG64** toolchain. The presets call plain `clang`/`clang++`, so run CMake from the CLANG64 shell or put `C:\msys64\clang64\bin` first on `PATH`.

```sh
pacman -S mingw-w64-clang-x86_64-{clang,cmake,ninja}
pacman -S mingw-w64-clang-x86_64-{vulkan-headers,vulkan-loader,shaderc,spirv-headers}   # release-vulkan only
```

- Build as described above; the output is `cpp\build\<preset>\bin\llmvoice_cpp.exe` and `llmvoice.dll`.
- The binaries are self-contained: they need no MSYS2 DLLs at runtime, only `vulkan-1.dll` from the GPU driver (for `release-vulkan`).
