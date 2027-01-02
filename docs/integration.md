# Integration

Function reference: [`llmvoice.h`](../cpp/src/llmvoice.h). Minimal example: [README](../README.md#usage).

## Linking

Artifacts: `cpp/build/<preset>/bin/llmvoice.{so,dll}`, `cpp/src/llmvoice.h`. The [release](https://github.com/janwilch/llm-to-voice/releases) zips contain the same files, including `llmvoice.dll.a`, in one folder.

| Platform | Link | Runtime |
|---|---|---|
| Linux | path to `llmvoice.so` (no `lib` prefix, `-lllmvoice` does not work) | rpath or `LD_LIBRARY_PATH` |
| Windows (MSYS2) | `cpp/build/<preset>/llmvoice.dll.a` | `llmvoice.dll` next to the `.exe` |

For runtime loading (`dlopen`, `LoadLibrary`, P/Invoke), the library alone is sufficient.

## Initialization

1. `llmvoiceSetLogFile` (optional; default: stderr)
2. `llmvoiceCreate`
3. `llmvoiceCreateLlmContext`
4. `llmvoiceCreateTtsVoiceDesignContext` or `llmvoiceCreateTtsBaseContext`
5. `llmvoiceWarmup` (optional)

- All steps block; 2 and 5 take seconds. Run them on a background thread, one at a time.
- Vulkan: the first launch on a machine takes considerably longer, as the driver compiles and caches the shaders.
- `llmvoiceCreateTtsVoiceDesignContext` generates a sample of the voice, so it blocks for a few seconds of speech generation.
- One handle supports every kind of voice that its TTS model supports, see [TTS models](#tts-models).
- Each handle loads its own copy of the models. Share one handle between characters, see [Chat history](#chat-history).
- `llmvoiceDestroy` also blocks.

## Threading and polling

| Function | Thread |
|---|---|
| `llmvoicePollPcm` | one thread, e.g. the audio callback |
| `llmvoicePollText`, `llmvoicePollReasoning`, `llmvoiceIsDone` | one thread, may differ from the PCM thread |
| `llmvoiceSubmit*`, `llmvoiceCancel`, `llmvoiceDestroy` | any, but never concurrent with a poll (use-after-free) |
| `llmvoiceCreateLlmContext*`, `llmvoiceCreateTts*Context`, `llmvoiceWarmup` | any, but only without a session in progress (not checked by the library) |
| `llmvoiceIsThinking` | any |

Example with an audio callback and a main loop:

```cpp
LlmvoiceHandle* voice;      // must outlive the audio device
std::mutex sessionMutex;
bool replying = false;
std::string reply;          // text whose audio has started

// audio thread; mono float at LLMVOICE_PCM_SAMPLE_RATE
void audioCallback(float* out, size_t frames) {
    size_t got = 0;
    if (std::unique_lock lock(sessionMutex, std::try_to_lock); lock.owns_lock()) {
        got = llmvoicePollPcm(voice, out, frames);
    }
    std::fill(out + got, out + frames, 0.0f);
}

// main thread
bool ask(const std::string& prompt) {
    std::lock_guard lock(sessionMutex);
    if (llmvoiceSubmitPipeline(voice, prompt.c_str(), true, 1024) != 0) {
        showError(llmvoiceLastError());
        return false;
    }
    reply.clear();
    replying = true;
    return true;
}

// main thread, once per frame; no lock needed
void update() {
    if (!replying) {
        return;
    }

    char buffer[256];
    while (const size_t bytes = llmvoicePollText(voice, buffer, sizeof buffer)) {
        reply.append(buffer, bytes);
    }
    showSubtitle(reply);

    if (llmvoiceIsDone(voice)) {
        replying = false;
        if (const std::string error = llmvoiceLastError(); !error.empty()) {
            showError(error);
        }
    }
}

// main thread
void interrupt() {
    std::lock_guard lock(sessionMutex);
    llmvoiceCancel(voice);
    replying = false;
}
```

- `llmvoiceSubmit*` fails until the previous session is fully polled or cancelled.
- Pipeline: a segment's text is released when the first frame of its audio is polled. Without PCM polling, no text is returned.
- Text chunks contain only complete UTF-8 characters, so each can be decoded on its own. Use a buffer of at least 4 bytes: a character that does not fit is not returned.
- Polling `llmvoicePollReasoning` is optional.
- `llmvoiceIsDone` does not account for the audio device's own buffer.
- `llmvoicePollPcm` returns fewer frames than requested until the first segment is ready, and whenever generation falls behind playback. Fill the rest with silence.

## Cancellation

- `llmvoiceCancel` blocks until the worker threads have exited and discards unread output. To keep it off the main loop, move submit, text polling and cancel to a separate thread.
- The partial reply stays in the chat history, including text that was generated but not played.

To truncate the last reply to the played segments:

```cpp
// call after interrupt()
bool forgetUnheard(const std::string& systemPrompt) {
    size_t count = 0;
    if (llmvoiceGetLlmMessageCount(voice, &count) != 0 || count == 0) {
        return false;
    }

    std::vector<LlmvoiceMessage> messages(count);
    for (size_t i = 0; i < count; i++) {
        if (llmvoiceGetLlmMessage(voice, i, &messages[i]) != 0) {
            return false;
        }
    }
    messages.back().contentUtf8 = reply.c_str();

    // messages are copied before the history is replaced
    return llmvoiceCreateLlmContextWithHistory(voice, systemPrompt.c_str(), messages.data(), count) == 0;
}
```

This reprocesses the entire history.

## Tags

- Syntax: `{{name}}`, with letters, digits and underscores.
- Returned by `llmvoicePollText`, not spoken. `llmvoiceSubmitTts` does not filter tags.
- Must be requested in the system prompt.
- Released with their segment, i.e. at the start of its audio, regardless of their position in it.
- Can be split across polls. Parse the accumulated text.
- No arguments or results. Tool calls: [#3](https://github.com/janwilch/llm-to-voice/issues/3).

## TTS models

`.ttsTalkerPath` and `.ttsCodecPath` select the model, which is detected from the files. The audio is always resampled to `LLMVOICE_PCM_SAMPLE_RATE`.

| Model | Tested | `...VoiceDesignContext` | `...BaseContext` | Transcript |
|---|---|---|---|---|
| [VoxCPM2](https://huggingface.co/ggml-org/VoxCPM2-GGUF) (default) | yes | yes | yes | ignored |
| [Qwen3-TTS Base](https://huggingface.co/ggml-org/Qwen3-TTS-12Hz-1.7B-Base-GGUF) | yes, English | no | yes | optional, clones better |
| [Kokoro](https://huggingface.co/ggml-org/Kokoro-82M-GGUF) | yes, English | no | no, built-in voice | – |
| Others [supported by llama.cpp](https://github.com/ggml-org/llama.cpp/blob/87ef6595c49b65301640336671e7324e366ea6ef/docs/multimodal/tts.md) | no | no | depends | depends |

- Unsupported: models for songs and live translation.
- A function that the model does not support fails, see `llmvoiceLastError`.
- Models with built-in voices use their first one until another voice is set. Choosing one by name and setting the language are not supported yet: [#6](https://github.com/janwilch/llm-to-voice/issues/6).
- To use a designed voice with a model that only clones: design it with VoxCPM2, save it with `/save-voice` in the REPL, and load the WAV and its transcript.

## LLM

`.llmModelPath` accepts any chat GGUF supported by the pinned llama.cpp. Prompts are formatted with the chat template in the GGUF.

- Reasoning is only returned by `llmvoicePollReasoning`; it is not part of the text, audio or chat history. Not fully supported: models that split a reply into channels, e.g. gpt-oss; channel names can end up in the reply.
- `noThink` requires support in the chat template. Otherwise, the model may reason regardless.
- Some chat templates only support a system prompt at the start, e.g. Qwen3.5 and MiniMax. `llmvoiceAddLlmMessage` and `llmvoiceCreateLlmContextWithHistory` then fail for system messages and leave the history unchanged.
- Some chat templates require that user and assistant messages alternate, starting with the user, e.g. Gemma 2 and Mistral. Any other history fails with `failed to format chat history`.

## Chat history

| Operation | Functions |
|---|---|
| Save | `llmvoiceGetLlmMessageCount`, `llmvoiceGetLlmMessage`; excludes the system prompt |
| Restore | `llmvoiceCreateLlmContextWithHistory` |
| Append without generating | `llmvoiceAddLlmMessage` |
| Switch character | save, restore the other history, `llmvoiceCreateTts*Context` |

- Restoring processes the whole history; duration grows with its length.
- If the history exceeds 80% of `.llmContextSize`, the oldest exchanges are removed permanently. The system prompt is kept.
- VoiceDesign: the same seed and description give the same voice. To avoid designing it again on every switch, save a spoken reply as a WAV once (`/save-voice` in the REPL) and use `llmvoiceCreateTtsBaseContext`.

## Latency

Time to first audio = LLM time for the first segment + TTS time for its first chunk.

| Measure | Effect |
|---|---|
| `release-vulkan` preset | runs on the GPU |
| `noThink = true` | no reasoning before the answer; lower answer quality. Changing it between prompts can reprocess the history, depending on the chat template |
| `llmvoiceWarmup` | moves one-time initialization (e.g. shader compilation) out of the first reply |
| `llmvoiceSetSegmenterConfig(voice, 24, 0)` | no merging of sentences (default: merge up to 60 bytes); less natural speech |

## FFI

| C | Notes |
|---|---|
| `bool` | 1 byte. C#: `[MarshalAs(UnmanagedType.I1)]` |
| `size_t` | C#: `nuint`, ctypes: `c_size_t` |
| `const char*` parameters and config fields | UTF-8, NUL-terminated, copied by the callee. C#: `[MarshalAs(UnmanagedType.LPUTF8Str)]` |
| `const char*` from `llmvoiceLastError`, `llmvoiceGetLlmMessage` | owned by the library, do not free. C#: declare as `IntPtr`, read with `Marshal.PtrToStringUTF8` |
| `LlmvoiceMessage` array | C#: declare `contentUtf8` as `IntPtr` and marshal the array manually; IL2CPP cannot marshal arrays of structs with strings |
| `llmvoicePollText`, `llmvoicePollReasoning` buffer | not NUL-terminated; use the returned length |

`llmvoiceLastError` is thread-local: call it on the thread of the failed call.

## Errors

| Symptom | Cause |
|---|---|
| No text | PCM is not polled |
| Generation stalls | text or PCM is not polled |
| Empty reply, no error | `maxTokens` used up by reasoning, or ≤ 0 |
| Truncated reply, no error | `maxTokens` reached |
| `LLM generation failed: decode failed` | context full; keep `maxTokens` ≤ 20% of `.llmContextSize` |
| `Cannot submit a new session while another session is in progress` | previous session not fully polled or cancelled |
| `failed to parse the chat template of the model`, `failed to format chat history` | chat template not supported by llama.cpp, or it rejects this order of messages |
| `the chat template of the model does not support system messages after the system prompt` | model only supports a system prompt at the start, see [LLM](#llm) |
| `llmvoiceWarmup` fails | no voice set |
| Setting the voice fails | not supported by the [TTS model](#tts-models), or the sample is unreadable |
| Audio plays at half speed | the device runs at 24 kHz; use `LLMVOICE_PCM_SAMPLE_RATE` (48 kHz) |
| Crash in submit, cancel or destroy | concurrent `llmvoicePollPcm` |
| Stale `llmvoiceLastError` after cancel | `llmvoiceIsDone` does not update it after a cancel |
