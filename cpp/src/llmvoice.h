#pragma once

// Call order:
//   llmvoiceCreate
//   llmvoiceCreateLlmContext
//   llmvoiceCreateTts*Context
//   llmvoiceWarmup               (optional, requires the TTS context)
//   llmvoiceSubmit*, poll until llmvoiceIsDone; repeat
//   llmvoiceDestroy
//
// Session: started by llmvoiceSubmit*, in progress until llmvoiceIsDone returns true or llmvoiceCancel. One per handle.
//
// Threads: calls on the same handle must not overlap, except:
//   - llmvoicePollPcm may run concurrently with llmvoicePollText, llmvoicePollReasoning and llmvoiceIsDone.
//   - llmvoiceIsThinking may be called from any thread.
// llmvoiceSubmit*, llmvoiceCancel and llmvoiceDestroy free the previous session: a concurrent poll is a use-after-free.
//
// Errors: functions return non-0 (or NULL) on failure and set llmvoiceLastError. Success does not clear it.
// Failures of a running session are reported by llmvoiceIsDone.
//
// Arguments: strings are UTF-8 and copied. Pointers must not be NULL unless stated otherwise.

// ReSharper disable CppUnusedIncludeDirective
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#define LLMVOICE_PCM_SAMPLE_RATE 48000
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

    // In tokens. History is limited to 80%; `maxTokens` should not exceed the remaining 20%.
    int llmContextSize;

    // Any text-to-speech model supported by llama.cpp; see docs/integration.md for what each can do.
    const char* ttsTalkerPath; // model GGUF
    const char* ttsCodecPath;  // matching mmproj GGUF

    // Ignored: the model determines how a voice can be set. Kept for ABI compatibility.
    int ttsMode;
} LlmvoiceConfig;

/// @brief Write the log output of llmvoice, llama.cpp and ggml to a file instead of stderr.
/// Process wide, not per handle. The file is truncated; NULL or "" restores stderr.
/// Call while nothing is generating, ideally before `llmvoiceCreate` to capture the model loading.
/// @return 0 on success, non-0 otherwise, see `llmvoiceLastError`.
LLMVOICE_API int llmvoiceSetLogFile(const char* pathUtf8);

/// @brief Load the models. Blocking. Each handle loads its own copy of the models.
/// @return NULL on failure, see `llmvoiceLastError`.
LLMVOICE_API LlmvoiceHandle* llmvoiceCreate(const LlmvoiceConfig*);

/// @brief Cancel a running session and free the handle. NULL is a no-op.
LLMVOICE_API void llmvoiceDestroy(LlmvoiceHandle*);

/// @brief Run a throwaway generation through both models to reduce the latency of the first reply. Blocking.
/// Requires a TTS context and no session in progress. Does not change the chat history.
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

/// @brief Create a fresh LLM context, replacing the chat history. Blocking.
/// Call before submitting to LLM or pipeline. Requires no session in progress.
/// @return 0 on success, non-0 otherwise.
LLMVOICE_API int llmvoiceCreateLlmContext(const LlmvoiceHandle*, const char* systemPromptUtf8);

/// @brief Like `llmvoiceCreateLlmContext`, continuing an earlier conversation.
/// If the history exceeds 80% of `llmContextSize`, the oldest exchanges are removed permanently, here and on every submit.
/// @param messages The messages following the system prompt, oldest first. May be NULL if messageCount is 0.
/// System messages fail if the chat template of the LLM does not support them here; the current context is then kept.
/// @return 0 on success, non-0 otherwise.
LLMVOICE_API int llmvoiceCreateLlmContextWithHistory(const LlmvoiceHandle*, const char* systemPromptUtf8,
                                                     const LlmvoiceMessage* messages, size_t messageCount);

/// @brief Append a message to the chat history, e.g. additional system information.
/// Nothing is generated; the LLM sees the message with the next submitted prompt.
/// Fails while a session is in progress, without an LLM context, or for a system message if the chat template of the LLM does not support any after the system prompt.
/// @param role LlmvoiceRole
/// @return 0 on success, non-0 otherwise.
LLMVOICE_API int llmvoiceAddLlmMessage(const LlmvoiceHandle*, int role, const char* contentUtf8);

/// @brief Number of messages in the chat history, not counting the system prompt.
/// Fails while a session is in progress.
/// @return 0 on success, non-0 otherwise.
LLMVOICE_API int llmvoiceGetLlmMessageCount(const LlmvoiceHandle*, size_t* count);

/// @brief Read one message of the chat history, e.g. to save the conversation. Index 0 follows the system prompt.
/// Replies are stored without their reasoning. Cancelled replies contain everything generated, including unpolled text.
/// Fails while a session is in progress.
/// @param out `out->contentUtf8` is valid until the history changes (context creation, added message or submit).
/// @return 0 on success, non-0 otherwise.
LLMVOICE_API int llmvoiceGetLlmMessage(const LlmvoiceHandle*, size_t index, LlmvoiceMessage* out);

/// @brief Set the voice from a description. Fails if the TTS model does not support it. Blocking: generates a short sample, which every segment then clones.
/// Call before submitting to TTS or pipeline. Requires no session in progress. Does not change the chat history.
/// @param seed The same seed and description give the same voice. Negative = random voice; it still stays the same within and across replies.
/// @param instructUtf8 Voice description. Must not be empty. Parentheses are removed.
/// @return 0 on success, non-0 otherwise.
LLMVOICE_API int llmvoiceCreateTtsVoiceDesignContext(const LlmvoiceHandle*, int64_t seed, const char* instructUtf8);

/// @brief Set the voice from a sample. Fails if the TTS model does not support it. Only the first 30 s are used; 5 to 10 s are enough, and longer samples delay every segment.
/// Call before submitting to TTS or pipeline. Requires no session in progress. Does not change the chat history.
/// @param transcriptPath Transcript of the sample (text file). NULL or "" = none. Some models clone better with one or require it, others ignore it.
/// @return 0 on success, non-0 otherwise.
LLMVOICE_API int llmvoiceCreateTtsBaseContext(const LlmvoiceHandle*, const char* wavPath, const char* transcriptPath);

/// @brief Configure how LLM output is split into segments, from the next submit on.
/// @param minSentenceLength Sentence ends before this many bytes are ignored (default 24).
/// @param minSegmentLength Sentences are merged until a segment has this many bytes; 0 disables merging (default 60).
LLMVOICE_API void llmvoiceSetSegmenterConfig(LlmvoiceHandle*, size_t minSentenceLength, size_t minSegmentLength);

/// @brief Submit a prompt to run through the whole pipeline (LLM -> segmenter -> TTS).
/// Both `pollText` and `pollPcm` must be polled: TTS stalls while DEFAULT_QUEUE_CAPA segments of text or more than 30 s of audio are unread.
/// Each segment's text is only returned by `pollText` once `pollPcm` has returned the start of its audio, so text appears as its audio starts.
/// Tags of the form `{{name}}` (letters, digits, underscores) in the LLM output are returned by `pollText` but never spoken.
/// @param noThink Skip the reasoning block: lower latency, lower answer quality. No effect if the chat template of the LLM does not support it.
/// @param maxTokens Limit for reasoning + answer. Must be > 0; there is no value for "unlimited".
/// @return 0 on success, non-0 otherwise.
LLMVOICE_API int llmvoiceSubmitPipeline(LlmvoiceHandle*, const char* promptUtf8, bool noThink, int maxTokens);

/// @brief Submit a prompt to run only through the LLM and optionally the segmenter.
/// Only `pollText` and `llmvoicePollReasoning` will yield output.
/// @param segment true: cleaned segments (no emoji). false: raw tokens.
/// @param noThink See `llmvoiceSubmitPipeline`.
/// @param maxTokens See `llmvoiceSubmitPipeline`.
/// @return 0 on success, non-0 otherwise.
LLMVOICE_API int llmvoiceSubmitLlm(LlmvoiceHandle*, const char* promptUtf8, bool segment, bool noThink, int maxTokens);

/// @brief Submit a text to run only through TTS, as a single segment. `{{tags}}` are not removed.
/// Only `pollPcm` will yield output.
/// @return 0 on success, non-0 otherwise.
LLMVOICE_API int llmvoiceSubmitTts(LlmvoiceHandle*, const char* textUtf8);

/// @brief Cancel the running session and discard its unread output. Blocks until its threads have exited.
/// The prompt and the partial reply stay in the chat history.
/// A following `llmvoiceIsDone` returns true without updating `llmvoiceLastError`.
LLMVOICE_API void llmvoiceCancel(LlmvoiceHandle*);

/// @brief Poll generated output from the LLM stage (optionally segmented). Non-blocking.
/// Not NUL-terminated. Never splits a UTF-8 character: one that is incomplete or does not fit is kept for a later call.
/// An incomplete character at the end of the output (e.g. `maxTokens` reached) is dropped.
/// @param maxBytes Should be at least 4, the longest UTF-8 character. If the next character does not fit, nothing is returned.
/// @return Number of bytes written, 0 if nothing is ready or the next character does not fit.
LLMVOICE_API size_t llmvoicePollText(LlmvoiceHandle*, char* dstUtf8, size_t maxBytes);

/// @brief Poll the reasoning of the LLM, without the markers around it. Non-blocking. Works in every mode with an LLM.
/// Optional: unread reasoning does not block anything and can still be polled after `llmvoiceIsDone`, until the next submit or cancel.
/// Not synchronized to the audio.
/// Call from the thread that calls `pollText`. Same rules for UTF-8 and `maxBytes` as `pollText`.
/// @return Number of bytes written, 0 if nothing is ready or the next character does not fit.
LLMVOICE_API size_t llmvoicePollReasoning(LlmvoiceHandle*, char* dstUtf8, size_t maxBytes);

/// @brief Poll generated output from the TTS stage. Non-blocking.
/// Mono float32 PCM at LLMVOICE_PCM_SAMPLE_RATE, range -1.0..1.0 (0 = silence).
/// @return Number of frames written, 0 if nothing is ready.
LLMVOICE_API size_t llmvoicePollPcm(LlmvoiceHandle*, float* dst, size_t maxFrames);

/// @brief Returns true while the LLM is generating its reasoning, e.g. to show a progress indicator.
/// Callable from any thread.
LLMVOICE_API bool llmvoiceIsThinking(const LlmvoiceHandle*);

/// @brief Returns true if all generation completed and all output except the reasoning was polled, or if there is no session.
/// Once a session is done, `llmvoiceLastError` holds the reason if a stage failed, or "" if all succeeded.
/// Output generated before a failure must still be polled. Call from the thread that calls `pollText`.
LLMVOICE_API bool llmvoiceIsDone(LlmvoiceHandle*);

/// @brief Human-readable reason for the most recent failure on this thread.
/// Valid until the next llmvoice call on this thread.
LLMVOICE_API const char* llmvoiceLastError(void);

#ifdef __cplusplus
}
#endif
