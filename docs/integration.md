# Integrating llmvoice

How to build the library into an app or game. [`llmvoice.h`](../cpp/src/llmvoice.h) is the reference for what each function requires and guarantees; this guide shows how they work together.

- [Add the library](#add-the-library)
- [Start up](#start-up)
- [Play audio and show text](#play-audio-and-show-text)
- [Let the user interrupt](#let-the-user-interrupt)
- [Trigger actions with tags](#trigger-actions-with-tags)
- [Save conversations and switch characters](#save-conversations-and-switch-characters)
- [Reduce the time to first audio](#reduce-the-time-to-first-audio)
- [Call it from other languages](#call-it-from-other-languages)
- [Troubleshooting](#troubleshooting)

## Add the library

[Build it](../README.md#3-build), then take `llmvoice.so` / `llmvoice.dll` from `cpp/build/<preset>/bin/` and the header `cpp/src/llmvoice.h`. Either load the library at runtime, as most engines and languages do, or link it:

- **Linux:** pass the path of `llmvoice.so` to the linker. It has no `lib` prefix, so `-lllmvoice` does not find it.
- **Windows (MSYS2):** link `cpp/build/<preset>/llmvoice.dll.a` and put `llmvoice.dll` next to your `.exe`.

## Start up

Call `llmvoiceSetLogFile` first if you want the model logs in a file instead of on stderr. Then follow the call order at the top of `llmvoice.h`; the [README example](../README.md#usage) shows it in code.

Create the handle once and keep it. Loading the models, creating an LLM context and warming up all block, for seconds or longer depending on the hardware, so run them on a background thread behind a loading screen. Finish one call before you start the next.

`.ttsMode` and the talker model are fixed per handle. Changing between voice design and cloning means destroying the handle and creating a new one, which also reloads the LLM.

## Play audio and show text

Typically an audio callback takes the PCM, while the main or game loop takes the text. Submitting, cancelling and destroying free the previous session, so they must never overlap with the callback. A mutex ensures that; the callback only *tries* to lock it, so it never waits:

```cpp
LlmvoiceHandle* voice;      // created before the audio device starts, destroyed after it stops
std::mutex sessionMutex;
bool replying = false;
std::string reply;          // what the user has seen and heard so far

// audio thread; the device runs at LLMVOICE_PCM_SAMPLE_RATE, mono float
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

What to expect:

- **Text follows the audio.** A segment's text appears when its audio starts, so it works as a subtitle. This also means that no text arrives while nobody polls the audio, e.g. if the device is paused.
- **A new prompt needs a finished session.** `ask` fails while a reply is still being generated or played. Call `interrupt` first to replace it.
- **`llmvoiceIsDone` is slightly early.** The audio device still plays its own buffer. Wait for that before closing it.
- **Text can end in the middle of a character** ([#2](https://github.com/janwilch/llm-to-voice/issues/2)). Collect the bytes as above, or use a decoder that keeps state between chunks.
- **Gaps in the audio** mean that the TTS is slower than real time on this hardware. Playback can only hide that by starting later.

For scripted lines, `llmvoiceSubmitTts` speaks a text without the LLM, and it is not added to the chat history. For text only, use `llmvoiceSubmitLlm`.

## Let the user interrupt

`llmvoiceCancel` waits for the running threads to stop. That can take a noticeable moment, especially on a CPU, and audio is silent meanwhile. If your frame loop cannot afford it, make all text-side calls (`ask`, `update`, `interrupt`) from one separate thread.

The LLM is usually ahead of the voice, so after an interruption the chat history contains sentences the user never heard, and the model assumes they were said. If that matters, replace the last reply with what was heard:

```cpp
// after interrupt(): keeps only the part of the last reply that was heard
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

    // copies the messages before it replaces the history they belong to
    return llmvoiceCreateLlmContextWithHistory(voice, systemPrompt.c_str(), messages.data(), count) == 0;
}
```

`reply` includes the whole segment that was playing. The LLM processes the entire history again here, so this costs time in long conversations. A cheaper alternative is to leave the history as it is and tell the model with `llmvoiceAddLlmMessage`, e.g. as a system message "The user interrupted you after: …".

## Trigger actions with tags

`{{name}}` tags (letters, digits, underscores) in the LLM's output are returned as text but never spoken. Describe them in the system prompt, for example:

> Start a sentence with {{smile}} or {{frown}} when it fits your mood.

Search the collected text for them rather than each chunk, since a tag can be split between two polls. Remove them before showing the text.

A tag arrives together with its segment, when that segment's audio *starts*, wherever in the segment it stands. For more precise timing, make the segments shorter (see below).

Tags carry no arguments and return no result. Real tool calls are planned in [#3](https://github.com/janwilch/llm-to-voice/issues/3).

## Save conversations and switch characters

**Save:** read the history with `llmvoiceGetLlmMessageCount` and `llmvoiceGetLlmMessage` while no session is in progress, and copy the strings. The system prompt is not part of it, so store that yourself.

**Restore:** pass the system prompt and the messages to `llmvoiceCreateLlmContextWithHistory`.

**Several characters** can share one handle, so the models are loaded only once. To switch, save the current history, then restore the other character's and set their voice with `llmvoiceCreateTts*Context`. All characters have to use the same `.ttsMode`. To keep a designed voice recognisable, always use the same seed and description.

Restoring takes longer the longer the history is, because the LLM has to process all of it.

**Long conversations:** once the history exceeds 80% of `.llmContextSize`, the oldest exchanges are dropped for good and `llmvoiceGetLlmMessage` no longer returns them. Keep your own copy if you need a full transcript. Facts the character must never forget belong in the system prompt.

## Reduce the time to first audio

The first audio needs one complete segment from the LLM and the start of its speech from the TTS. In the order worth trying:

1. **Use the GPU** with the `release-vulkan` preset.
2. **Skip reasoning** with `noThink = true`. Otherwise the whole reasoning comes before the first word. If you need it, show a progress indicator while `llmvoiceIsThinking` returns true.
3. **Warm up** before the first prompt.
4. **Shorten the segments** with `llmvoiceSetSegmenterConfig`. By default, sentences are merged until they have 60 bytes; `(voice, 24, 0)` speaks every sentence on its own. Short segments sound less natural.
5. **Ask for a short first sentence** in the system prompt.

## Call it from other languages

All functions use the C calling convention. Points that commonly go wrong:

- **`bool` is one byte.** C# marshals it as four by default, so use `[MarshalAs(UnmanagedType.I1)]` for parameters and return values.
- **`size_t` is pointer-sized:** `nuint` in C#, `c_size_t` in Python's ctypes.
- **Strings are UTF-8** and NUL-terminated when passed in. On Windows, default string marshalling often uses another encoding.
- **Do not free returned strings.** Declare the result of `llmvoiceLastError` as a raw pointer and copy the text. Automatic conversion to a C# `string` tries to free it.
- **Read `llmvoiceLastError` on the thread that made the failing call.** It is stored per thread, and async code may continue on another one.
- **Polled text is not NUL-terminated.** Use the returned byte count, and a stateful decoder such as `Encoding.UTF8.GetDecoder()` in C# or `codecs.getincrementaldecoder("utf-8")` in Python.

## Troubleshooting

| Symptom | Cause and remedy |
|---|---|
| No text arrives | The audio is not being polled. |
| Generation stops partway | One of the two outputs is not being polled. |
| The reply is empty, without an error | The reasoning used up `maxTokens`. Raise it or set `noThink`. |
| The reply breaks off | `maxTokens` was reached. |
| "LLM generation failed: decode failed" | The context is full: prompt, history and reply must fit into `.llmContextSize`. Keep `maxTokens` within 20% of it. |
| "Cannot submit a new session while another session is in progress" | The previous output has not been polled completely. Keep polling or cancel. |
| The warmup fails | The voice has not been set, see `llmvoiceLastError`. |
| The voice changes within a reply | The seed is negative, i.e. random for every segment. |
| Crash while submitting, cancelling or destroying | The audio callback polls at the same time. |
| An old error shows up after a cancel | `llmvoiceIsDone` does not update `llmvoiceLastError` after a cancel. Do not read it then. |

If that does not help, the log file usually says more than the error message, as it includes the output of llama.cpp and qwentts.cpp.
