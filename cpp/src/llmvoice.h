#pragma once

// Typical call order:
//   llmvoiceCreate
//   llmvoiceCreateTts*Context    the voice; required before llmvoiceWarmup
//   llmvoiceWarmup               optional, makes the first reply faster
//   llmvoiceCreateLlmContext     the system prompt; after the warmup, which discards what the LLM has already processed
//   repeat: llmvoiceSubmit*, then poll until llmvoiceIsDone
//   llmvoiceDestroy
//
// Sessions: each submit starts a session, which generates on background threads. It is in progress until all of its
// output has been polled (llmvoiceIsDone returns true) or it is cancelled. A handle runs one session at a time.
//
// Threads: calls on the same handle must not overlap, except that
//   - llmvoicePollPcm may run on one other thread, such as an audio callback, while llmvoicePollText and llmvoiceIsDone
//     are called elsewhere.
//   - llmvoiceIsThinking may be called from any thread.
// llmvoiceSubmit*, llmvoiceCancel and llmvoiceDestroy free the previous session, so no poll may be running at the same
// time: hold a lock around them that the audio callback only tries to take (see playbackCallback in main.cpp).
//
// Errors: a failing call returns non-0 (or NULL) and sets llmvoiceLastError. A successful call does not clear it. A stage
// that fails while generating is reported once llmvoiceIsDone returns true.
//
// Arguments: strings are UTF-8 and copied, so they can be freed after the call. Pointers must not be NULL unless stated.

// ReSharper disable CppUnusedIncludeDirective
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#define LLMVOICE_PCM_SAMPLE_RATE 24000
#define DEFAULT_QUEUE_CAPA 64

// LLMVOICE_BUILDING is defined only while compiling the llmvoice library itself.
#if defined(_WIN32)
#  ifdef LLMVOICE_BUILDING
#    define LLMVOICE_API __declspec(dllexport)
#  else
#    define LLMVOICE_API __declspec(dllimport)
#  endif
#else
#  define LLMVOICE_API __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

typedef struct LlmvoiceHandle LlmvoiceHandle;

typedef struct {
    const char* llmModelPath;

    // In tokens. The history is trimmed to 80% of it, so keep `maxTokens` of a submit within the remaining 20%.
    int llmContextSize;

    const char* ttsTalkerPath;
    const char* ttsCodecPath;

    // 0=Base, 1=VoiceDesign. Must match the talker model and is fixed for the lifetime of the handle.
    int ttsMode;
} LlmvoiceConfig;

/// @brief Write the log output of llmvoice, llama.cpp, ggml and qwentts.cpp to a file instead of stderr.
/// Process wide, not per handle. The file is truncated; NULL or "" restores stderr.
/// Call while nothing is generating, ideally before `llmvoiceCreate` to capture the model loading.
/// @return 0 on success, non-0 otherwise, see `llmvoiceLastError`.
LLMVOICE_API int llmvoiceSetLogFile(const char* pathUtf8);

/// @brief Load the models. Blocks until they are loaded.
/// Only one handle may exist at a time per process.
/// @return NULL on failure, see `llmvoiceLastError`.
LLMVOICE_API LlmvoiceHandle* llmvoiceCreate(const LlmvoiceConfig*);

/// @brief Cancel a running session and free the handle. NULL is a no-op.
LLMVOICE_API void llmvoiceDestroy(LlmvoiceHandle*);

/// @brief Run a throwaway generation through both models, so the first real one starts faster. Blocks until done.
/// Requires a TTS context. Keeps the chat history, but the LLM has to process it again with the next prompt: create the LLM context afterwards.
/// Call while no session is in progress.
/// @return 0 on success, non-0 otherwise.
LLMVOICE_API int llmvoiceWarmup(const LlmvoiceHandle*);

typedef enum {
    LLMVOICE_ROLE_SYSTEM = 0,
    LLMVOICE_ROLE_USER = 1,
    LLMVOICE_ROLE_ASSISTANT = 2
} LlmvoiceRole;

/// @brief One message of the chat history.
typedef struct {
    int role; // LlmvoiceRole
    const char* contentUtf8;
} LlmvoiceMessage;

/// @brief Start a new chat, replacing the current history. Blocks while the LLM processes the system prompt.
/// Call before submitting to LLM or pipeline, while no session is in progress.
/// @return 0 on success, non-0 otherwise.
LLMVOICE_API int llmvoiceCreateLlmContext(const LlmvoiceHandle*, const char* systemPromptUtf8);

/// @brief Like `llmvoiceCreateLlmContext`, continuing an earlier conversation.
/// If the history exceeds 80% of `llmContextSize`, the oldest exchanges are dropped for good. This also applies to every later submit.
/// @param messages The messages following the system prompt, oldest first. May be NULL if messageCount is 0.
/// @return 0 on success, non-0 otherwise.
LLMVOICE_API int llmvoiceCreateLlmContextWithHistory(const LlmvoiceHandle*, const char* systemPromptUtf8,
                                                     const LlmvoiceMessage* messages, size_t messageCount);

/// @brief Append a message to the chat history, e.g. additional system information.
/// Nothing is generated; the LLM sees the message with the next submitted prompt.
/// Fails while a session is in progress or without an LLM context.
/// @param role LlmvoiceRole
/// @return 0 on success, non-0 otherwise.
LLMVOICE_API int llmvoiceAddLlmMessage(const LlmvoiceHandle*, int role, const char* contentUtf8);

/// @brief Number of messages in the chat history, not counting the system prompt.
/// Fails while a session is in progress.
/// @return 0 on success, non-0 otherwise.
LLMVOICE_API int llmvoiceGetLlmMessageCount(const LlmvoiceHandle*, size_t* count);

/// @brief Read one message of the chat history, e.g. to save the conversation. Index 0 follows the system prompt.
/// Replies are stored without their reasoning block. A cancelled reply is stored as far as it was generated, which can be
/// further than what was polled or heard, or empty. Fails while a session is in progress.
/// @param out `out->contentUtf8` is valid until the history changes (context creation, added message or submit).
/// @return 0 on success, non-0 otherwise.
LLMVOICE_API int llmvoiceGetLlmMessage(const LlmvoiceHandle*, size_t index, LlmvoiceMessage* out);

/// @brief Set the voice by description. Requires a handle created in VoiceDesign mode.
/// Call before submitting to TTS or pipeline, while no session is in progress. The chat history is not affected.
/// @param seed Use the same seed to keep the voice consistent. Negative = random for every segment, so the voice may change within a reply.
/// @param instructUtf8 Description of the voice, e.g. "An old man with a deep, calm voice." Must not be empty.
/// @return 0 on success, non-0 otherwise.
LLMVOICE_API int llmvoiceCreateTtsVoiceDesignContext(const LlmvoiceHandle*, int64_t seed, const char* instructUtf8);

/// @brief Set the voice by cloning a sample. Requires a handle created in Base mode.
/// Call before submitting to TTS or pipeline, while no session is in progress. The chat history is not affected.
/// @param transcriptPath Text file with the transcript of the sample. NULL or "" = none (x-vector-only cloning, lower fidelity).
/// @return 0 on success, non-0 otherwise.
LLMVOICE_API int llmvoiceCreateTtsBaseContext(const LlmvoiceHandle*, const char* wavPath, const char* transcriptPath);

/// @brief Configure how LLM output is split into segments, from the next submit on.
/// @param minSentenceLength Sentence ends before this many bytes are ignored (default 24).
/// @param minSegmentLength Sentences are merged until a segment has this many bytes; 0 disables merging (default 60).
LLMVOICE_API void llmvoiceSetSegmenterConfig(LlmvoiceHandle*, size_t minSentenceLength, size_t minSegmentLength);

/// @brief Submit a prompt to run through the whole pipeline (LLM -> segmenter -> TTS).
/// Both `pollText` and `pollPcm` must be polled, or generation stalls: TTS waits while DEFAULT_QUEUE_CAPA segments of text or more than 30 s of audio are unread.
/// Each segment's text is only returned by `pollText` once `pollPcm` has returned the start of its audio, so text appears as its audio starts.
/// Polling only the text therefore returns nothing.
/// Tags of the form `{{name}}` (letters, digits, underscores) in the LLM output are returned by `pollText` but never spoken.
/// @param noThink Skip the reasoning before the answer: faster first audio, lower answer quality.
/// @param maxTokens Limit for the reply, including its reasoning. If the reasoning uses it up, there is no answer.
/// @return 0 on success, non-0 otherwise.
LLMVOICE_API int llmvoiceSubmitPipeline(LlmvoiceHandle*, const char* promptUtf8, bool noThink, int maxTokens);

/// @brief Submit a prompt to run only through the LLM and optionally the segmenter.
/// Only `pollText` will yield output.
/// @param segment true: text arrives in segments, without reasoning and emoji. false: raw tokens as they are generated, including the `<think>` block.
/// @param noThink See `llmvoiceSubmitPipeline`.
/// @param maxTokens See `llmvoiceSubmitPipeline`.
/// @return 0 on success, non-0 otherwise.
LLMVOICE_API int llmvoiceSubmitLlm(LlmvoiceHandle*, const char* promptUtf8, bool segment, bool noThink, int maxTokens);

/// @brief Submit a text to run only through TTS, as a single segment. It is spoken as is, including any `{{tags}}`.
/// Only `pollPcm` will yield output.
/// @return 0 on success, non-0 otherwise.
LLMVOICE_API int llmvoiceSubmitTts(LlmvoiceHandle*, const char* textUtf8);

/// @brief Cancel the running session and discard its unread output. Blocks until its threads have stopped.
/// Afterwards `llmvoiceIsDone` returns true without updating `llmvoiceLastError`, and the next prompt can be submitted right away.
/// The prompt and the reply generated so far stay in the chat history, see `llmvoiceGetLlmMessage`.
LLMVOICE_API void llmvoiceCancel(LlmvoiceHandle*);

/// @brief Poll generated output from the LLM stage (optionally segmented). Does not wait for output.
/// The text is not NUL-terminated and can end in the middle of a UTF-8 character: join the chunks before decoding them.
/// @return Number of bytes written, 0 if nothing is ready.
LLMVOICE_API size_t llmvoicePollText(LlmvoiceHandle*, char* dstUtf8, size_t maxBytes);

/// @brief Poll generated output from the TTS stage. Does not wait for output, so it can be called from an audio callback.
/// Mono float32 PCM at LLMVOICE_PCM_SAMPLE_RATE, range -1.0..1.0 (0 = silence).
/// @return Number of frames written. Fewer than `maxFrames` (or 0) if TTS has not caught up: fill the rest with silence.
LLMVOICE_API size_t llmvoicePollPcm(LlmvoiceHandle*, float* dst, size_t maxFrames);

/// @brief Returns true while the LLM is generating its reasoning block, e.g. to show a progress indicator.
/// The reasoning itself is never returned by `pollText` in segmented modes. Callable from any thread.
LLMVOICE_API bool llmvoiceIsThinking(const LlmvoiceHandle*);

/// @brief Returns true if all generation completed and all output was polled, or if there is no session.
/// Once a session is done, `llmvoiceLastError` holds the reason if a stage failed, or "" if all succeeded.
/// After a failure, output generated before it still has to be polled (or cancelled).
/// Call from the thread that polls the text. The audio device may still be playing what was polled last.
LLMVOICE_API bool llmvoiceIsDone(LlmvoiceHandle*);

/// @brief Human-readable reason for the most recent failure on this thread. Only meaningful right after a call failed or `llmvoiceIsDone` completed a session.
/// Valid until the next llmvoice call on this thread.
LLMVOICE_API const char* llmvoiceLastError(void);

#ifdef __cplusplus
}
#endif
