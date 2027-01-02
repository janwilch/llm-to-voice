# Contributing

Setup: [README](README.md#getting-started). The tests do not need the models.

## Project layout

```
cpp/
├── CMakeLists.txt      dependency setup and targets
├── patches/            patches applied to the ggml in the fetched llama.cpp
├── src/
│   ├── llmvoice.h      public C API
│   ├── llmvoice.cpp    sessions, worker threads and polling
│   ├── LlmvoiceInternal.hpp  creates a handle with other backends, for tests
│   ├── llm/            LLM backend (llama.cpp), chat template, chat history
│   ├── tts/            TTS backend (llama.cpp's libmtmd)
│   ├── segmenter/      text → speakable segments, {{tags}}
│   ├── threading/      blocking queue, lock-free PCM ring buffer
│   ├── logging/        one log for llmvoice and llama.cpp
│   ├── helpers/        file helpers
│   └── main.cpp        chat REPL
└── tests/              Catch2 tests, no models needed
docs/integration.md     integration guide
scripts/bench.sh        benchmark with the real models
```

## Architecture

`llmvoiceSubmitPipeline` starts one session with three worker threads:

```
LLM THREAD:        ILlmBackend.synthesize(prompt) -> answer: llmTokenQueue, reasoning: buffer
SEGMENTER THREAD:  llmTokenQueue -> cleaned segments -> segmentsToTtsQueue
TTS THREAD:        for each segment:
                     segmentsOutPcmStart.push(pcmOut.totalWritten)
                     segmentsOutQueue.push(segment)
                     ITtsBackend.synthesizeToBuffer(segment w/o {{tags}}, pcmOut)  // ring buffer

llmvoicePollText:  RETURN bytes from segmentsOutQueue, once pcmOut.totalRead > the segment's start
llmvoicePollReasoning: RETURN bytes from the reasoning buffer
llmvoicePollPcm:   RETURN frames from pcmOut
llmvoiceIsDone:    RETURN no thread running AND all outputs drained, except the reasoning
llmvoiceCancel:    cancel backends, close queues, join threads
```

`llmvoiceSubmitLlm`: LLM, optionally segmenter. `llmvoiceSubmitTts`: TTS only.

Invariants:

- Every blocking wait in a worker ends when the queues are closed and the backends cancelled.
- A failing stage cancels the stages before it.
- No exception crosses the C API (`guarded`) or leaves a worker thread (`startWorker`).
- `llmvoicePollPcm` does not block.
- Only `llmvoice*` functions are exported. Reason: see `BUILD_SHARED_LIBS` in [`CMakeLists.txt`](cpp/CMakeLists.txt).

## Tests

From `cpp/`:

```sh
cmake --preset release
cmake --build --preset release
ctest --test-dir build/release --output-on-failure
```

- `pipeline_test`: the pipeline through the C API, with the backends from `tests/FakeBackends.hpp`. Add tests for threading, cancellation and failures here.
- `chat_template_test`: prompts for the chat templates shipped with llama.cpp.
- `[!shouldfail]` marks tests for known bugs. Remove it with the fix.
- The real engines are only covered by the [benchmark](README.md#benchmark), which fails on errors, not on slow results. After changes to `LlamaCppBackend` or `MtmdTtsBackend`, test manually in the REPL: multiple turns, `/think on|off`, Ctrl+C during a reply.

ThreadSanitizer, required after threading changes (Linux; Ubuntu 24.04: `libclang-rt-18-dev`):

```sh
cmake --preset tsan
cmake --build --preset tsan
ctest --preset tsan
```

CI:

- Linux and Windows: `release` (with tests) and `release-vulkan` (build only)
- Linux: `tsan`; start the zips on a plain Ubuntu
- `master` or manual start: benchmark on a Linux CPU, see the job summary and the `benchmark` artifact

## Adding a TTS model

Models supported by llama.cpp need no code, unless they differ from the defaults of `ModelTraits` in [`MtmdTtsBackend.cpp`](cpp/src/tts/MtmdTtsBackend.cpp), e.g. by designing voices from a description. After testing, add the model to the table in [`docs/integration.md`](docs/integration.md#tts-models).

## C API changes

- Document preconditions, thread, blocking behaviour and failure state in `llmvoice.h`.
- Keep [`docs/integration.md`](docs/integration.md) in sync.
- Keep the ABI of existing structs and functions. Extensible configuration: [#7](https://github.com/janwilch/llm-to-voice/issues/7).

## Updating llama.cpp

1. Change `GIT_TAG` in [`CMakeLists.txt`](cpp/CMakeLists.txt) and recheck the comments on it.
2. Configure. If a patch does not apply, rebase it, or delete it if it was merged upstream.
3. Run the tests and the REPL. The APIs of libmtmd and llama-common are not stable.

After editing a patch, delete `_deps/llama_cpp-*` in the build folder and reconfigure.

## Releases

Pushing a `v*` tag builds and publishes a GitHub release. The Linux zips require the glibc of the runner image in [`build.yml`](.github/workflows/build.yml); when changing it, update the README.
