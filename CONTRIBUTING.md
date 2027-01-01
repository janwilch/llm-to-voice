# Contributing

How the library works inside, and how to change and test it. To set up the tools and build, follow [Getting started](README.md#getting-started); you need the models only to hear the result.

## Project layout

```
cpp/
├── CMakeLists.txt      dependency setup (one shared ggml) and targets
├── patches/            patches applied to the fetched ggml and llama.cpp
├── src/
│   ├── llmvoice.h      public C API: the reference for users
│   ├── llmvoice.cpp    sessions, worker threads and polling
│   ├── LlmvoiceInternal.hpp  creates a handle with other backends, for tests
│   ├── llm/            LLM backend (llama.cpp), chat history
│   ├── tts/            TTS backend (qwentts.cpp)
│   ├── segmenter/      text → speakable segments, <think> blocks, {{tags}}
│   ├── threading/      blocking queue, lock-free PCM ring buffer
│   ├── logging/        one log for llmvoice and both engines
│   ├── helpers/        file and enum helpers
│   └── main.cpp        chat REPL, a user of the C API
└── tests/              Catch2 tests, no models needed
docs/integration.md     how to use the library in an app
```

## How a prompt becomes speech

`llmvoiceSubmitPipeline` starts a session with three threads, connected by queues:

```
LLM THREAD:        ILlmBackend.synthesizeToQueue(prompt, llmTokenQueue)
SEGMENTER THREAD:  llmTokenQueue -> cleaned segments (w/o <think>) -> segmentsToTtsQueue
TTS THREAD:        for each segment:
                     segmentsOutPcmStart.push(pcmOut.totalWritten)
                     segmentsOutQueue.push(segment)
                     ITtsBackend.synthesizeToBuffer(segment w/o {{tags}}, pcmOut)  // ring buffer

llmvoicePollText:  RETURN bytes from segmentsOutQueue, once pcmOut.totalRead > the segment's start
llmvoicePollPcm:   RETURN frames from pcmOut
llmvoiceIsDone:    RETURN no thread running AND all outputs drained
llmvoiceCancel:    cancel backends, close queues, join threads
```

`llmvoiceSubmitLlm` runs only the LLM and optionally the segmenter, `llmvoiceSubmitTts` only the TTS.

Keep these properties when changing the pipeline:

- **Every wait can be cancelled.** A thread may block on a full or empty queue, or on a full PCM buffer. Closing the queues and cancelling the backends must wake it, or `llmvoiceCancel` never returns.
- **A failing stage stops the stages before it,** which would otherwise block on a queue that nobody empties any more.
- **No exception crosses the C API.** API calls use `guarded`, threads use `startWorker`.
- **`PollPcm` never blocks,** as it runs in audio callbacks.
- **Only `llmvoice*` functions are exported.** See the notes on ggml in [`CMakeLists.txt`](cpp/CMakeLists.txt) for why.

## Test

From `cpp/`:

```sh
cmake --preset release
cmake --build --preset release
ctest --test-dir build/release --output-on-failure
```

`pipeline_test` covers the pipeline through the C API, using the scripted LLM and the tone-generating TTS from `tests/FakeBackends.hpp`. Put tests for anything that involves threads, cancelling or failures there. A test for a known, unfixed bug is tagged `[!shouldfail]`: it starts to fail once the bug is fixed, and the tag can go.

After changes to threading, also run ThreadSanitizer (Linux). It needs Clang's sanitizer runtime, on Ubuntu 24.04 `libclang-rt-18-dev`:

```sh
cmake --preset tsan
cmake --build --preset tsan
ctest --preset tsan
```

No test runs the real engines. After changes to `Qwen3Backend` or `Qwen3TtsBackend`, try the REPL with the real models: a few turns, `/think on` and `off`, and Ctrl+C during a reply.

CI builds Linux and Windows, each for CPU and Vulkan. It runs the tests in the CPU builds and ThreadSanitizer on Linux, but never generates on a GPU.

## Change the C API

- Document what callers must know in `llmvoice.h`: when it may be called, from which thread, whether it blocks, and the state after a failure.
- Update [`docs/integration.md`](docs/integration.md) if it changes how the functions are used together.
- Do not change existing structs or signatures without need, since applications load the library without recompiling. Plans for an extensible configuration are in [#7](https://github.com/janwilch/llm-to-voice/issues/7).

## Update llama.cpp or qwentts.cpp

Both are pinned to a commit in [`CMakeLists.txt`](cpp/CMakeLists.txt) and share llama.cpp's ggml. The comments there explain what to compare when changing a `GIT_TAG`. Beyond that:

- If a patch no longer applies, configuring stops. Rebase it, or delete it if upstream has made the same change.
- After editing a patch, delete `_deps/llama_cpp-*` in the build folder and configure again, because the old version is already applied there.
- `deps_smoke` checks that both engines still share one ggml. Also try the REPL with the real models.

## Release

Pushing a tag `v*` runs CI and publishes its builds as a GitHub release. See [#14](https://github.com/janwilch/llm-to-voice/issues/14) for the current problems with these zips.
