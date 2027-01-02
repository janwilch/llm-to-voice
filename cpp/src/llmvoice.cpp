#include "llmvoice.h"
#include "LlmvoiceInternal.hpp"
#include "helpers/Utf8.hpp"
#include "llm/ILlmBackend.hpp"
#include "llm/LlamaCppBackend.hpp"
#include "logging/Log.hpp"
#include "segmenter/Segmenter.hpp"
#include "threading/BlockingQueue.hpp"
#include "threading/SpscRingBuffer.hpp"
#include "tts/ITtsBackend.hpp"
#include "tts/Qwen3TtsBackend.hpp"

#include <atomic>
#include <chrono>
#include <cstring>
#include <exception>
#include <format>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

constexpr size_t PCM_BUFFER_SECONDS = 30;

using Clock = std::chrono::steady_clock;

static_assert(LLMVOICE_ROLE_SYSTEM == static_cast<int>(ChatRole::System));
static_assert(LLMVOICE_ROLE_USER == static_cast<int>(ChatRole::User));
static_assert(LLMVOICE_ROLE_ASSISTANT == static_cast<int>(ChatRole::Assistant));

// ---------------------- "private" types ----------------------

 // ReSharper disable once CppUseInternalLinkage
struct PipelineSession {
    const Clock::time_point started = Clock::now();

    // the answer only, see `reasoning`
    BlockingQueue<std::string> llmTokenQueue { DEFAULT_QUEUE_CAPA };
    BlockingQueue<std::string> segmentsToTtsQueue { DEFAULT_QUEUE_CAPA };
    BlockingQueue<std::string> segmentsOutQueue { DEFAULT_QUEUE_CAPA };
    // pipeline only: for each segment in segmentsOutQueue, the pcmOut position where its audio starts; pushed before the segment
    BlockingQueue<size_t> segmentsOutPcmStart { DEFAULT_QUEUE_CAPA };

    bool segment = false;
    // pipeline only: text is held back until its audio is polled
    bool syncTextToPcm = false;

    // taken from the output queue, but not returned by llmvoicePollText yet; may end with an incomplete character
    std::string unreadText;
    bool llmTextStarted = false;

    struct PendingSegment {
        std::string text;
        size_t pcmStart;
    };
    std::optional<PendingSegment> pendingSegment;

    // not returned by llmvoicePollReasoning yet. Unbounded, since polling it is optional: it must not block the LLM
    std::mutex reasoningMutex;
    std::string reasoning;

    SpscRingBuffer<float> pcmOut { LLMVOICE_PCM_SAMPLE_RATE * PCM_BUFFER_SECONDS };

    // the session is done once no worker is running anymore and all outputs are drained
    std::atomic<int> runningWorkers { 0 };

    // first failure of any worker thread, handed to the caller by llmvoiceIsDone
    std::mutex errorMutex;
    std::string error;

    void fail(std::string message) {
        std::lock_guard lock(errorMutex);
        logLineToFile(std::format("[llmvoice] {}", message));
        if (error.empty()) {
            error = std::move(message);
        }
    }

    // declared last, so they are destroyed (= joined) first, while everything they use still exists
    std::jthread llmThread;
    std::jthread segmentThread;
    std::jthread ttsThread;
};

 // ReSharper disable once CppUseInternalLinkage
 // ReSharper disable once CppClassNeverUsed
struct LlmvoiceHandle {
    std::unique_ptr<ILlmBackend> llmBackend;
    std::unique_ptr<ITtsBackend> ttsBackend;
    SegmentFunction segment;

    SegmenterConfig segmenterConfig;

    std::unique_ptr<PipelineSession> session;
};

// ---------------------- "private" helpers ----------------------

static double secondsSince(const Clock::time_point start) {
    return std::chrono::duration<double>(Clock::now() - start).count();
}

// errno-style: set by a failing API call, read by llmvoiceLastError on the same thread
thread_local std::string lastError;

static void setError(std::string message) {
    lastError = std::move(message);
}

/// @brief A failure of an API call: handed to the caller and recorded in the log file.
static void reportError(const char* message) {
    logLineToFile(std::format("[llmvoice] {}", message));
    setError(message);
}

/// @brief Runs `body`, converting any exception into the thread-local error, since exceptions must not cross the C ABI.
/// @return `true` if `body` completed without throwing.
template <typename F>
static bool guarded(F&& body) noexcept {
    try {
        body();
        return true;
    }
    catch (const std::exception& ex) {
        reportError(ex.what());
    }
    catch (...) {
        reportError("unknown error");
    }
    return false;
}

/// @brief Starts a session worker thread. It counts as running until `work` returns; exceptions are recorded as the session error instead of terminating the process.
template <typename F>
static std::jthread startWorker(PipelineSession* session, const char* stage, F work) {
    // count *before* starting, so llmvoiceIsDone can never see 0 while the thread is still starting up
    session->runningWorkers.fetch_add(1);

    try {
        return std::jthread([session, stage, work = std::move(work)]() mutable -> void {
            try {
                work();
            }
            catch (const std::exception& ex) {
                session->fail(std::format("{} failed: {}", stage, ex.what()));
            }
            catch (...) {
                session->fail(std::format("{} failed: unknown error", stage));
            }

            // release: everything this worker wrote is visible to whoever sees the decrement
            session->runningWorkers.fetch_sub(1, std::memory_order_release);
        });
    }
    catch (...) {
        session->runningWorkers.fetch_sub(1);
        throw;
    }
}

static BlockingQueue<std::string>& textOutputQueue(PipelineSession& session) {
    return session.segment
        ? session.segmentsOutQueue
        : session.llmTokenQueue;
}

static bool isSessionDone(PipelineSession& session) {
    // workers first: once none is running, nothing can be added to the outputs anymore, so the empty checks are final
    return session.runningWorkers.load(std::memory_order_acquire) == 0
        && session.unreadText.empty()
        && !session.pendingSegment
        && textOutputQueue(session).empty()
        && session.pcmOut.available() == 0;
}

/// @brief Stops all workers of the current session and destroys it. Blocks until all worker threads have exited.
static void cancelSession(LlmvoiceHandle* handle) {
    handle->llmBackend->cancel();
    handle->ttsBackend->cancel();

    if (!handle->session) {
        return;
    }

    // unblock workers waiting on a queue; the backends' cancel flags stop the rest
    handle->session->llmTokenQueue.close();
    handle->session->segmentsToTtsQueue.close();
    handle->session->segmentsOutQueue.close();
    handle->session->segmentsOutPcmStart.close();
    handle->session.reset();
}

/// @throws std::runtime_error if a session is still in progress, so the LLM history may be in use.
static void requireNoSession(const LlmvoiceHandle* handle) {
    if (handle->session && !isSessionDone(*handle->session)) {
        throw std::runtime_error("the chat history is not accessible while a session is in progress");
    }
}

/// @brief Validates and copies a message passed in by the caller.
static ChatMessage toChatMessage(const int role, const char* contentUtf8) {
    if (role < LLMVOICE_ROLE_SYSTEM || role > LLMVOICE_ROLE_ASSISTANT) {
        throw std::invalid_argument(std::format("unsupported role: {}", role));
    }
    if (contentUtf8 == nullptr) {
        throw std::invalid_argument("message content must not be null");
    }
    return { static_cast<ChatRole>(role), contentUtf8 };
}

/// @brief Replaces a finished session with a fresh one.
/// @throws std::runtime_error if a session is still in progress.
static PipelineSession* beginSession(LlmvoiceHandle* handle) {
    if (handle->session) {
        if (!isSessionDone(*handle->session)) {
            throw std::runtime_error("Cannot submit a new session while another session is in progress");
        }
        handle->session.reset();
    }

    // no worker is running here, so no synthesis can race the reset
    handle->llmBackend->resetCancel();
    handle->ttsBackend->resetCancel();

    handle->session = std::make_unique<PipelineSession>();
    return handle->session.get();
}

/// @brief Starts the LLM worker, which pushes the answer to the session's token queue and keeps the reasoning apart.
static std::jthread startLlm(LlmvoiceHandle* handle, PipelineSession* session, const char* promptUtf8, const bool noThink, const int maxTokens) {
    return startWorker(session, "LLM generation", [handle, session, prompt = std::string(promptUtf8), noThink, maxTokens] {
        // the consumer blocks on pop(), so the queue has to close on every exit path
        QueueCloser closer { session->llmTokenQueue };

        handle->llmBackend->synthesize(prompt, [session](LlmPiece piece) {
            if (!piece.reasoning) {
                return session->llmTokenQueue.push(std::move(piece.text));
            }

            std::lock_guard lock(session->reasoningMutex);
            session->reasoning += piece.text;
            return true;
        }, noThink, maxTokens);
    });
}

/// @brief Starts the segmenter worker, which turns the session's LLM tokens into segments pushed to `outQueue`.
static std::jthread startSegmenter(LlmvoiceHandle* handle, PipelineSession* session, BlockingQueue<std::string>& outQueue) {
    // copied, so a later llmvoiceSetSegmenterConfig does not race this session
    return startWorker(session, "segmentation", [handle, session, &outQueue, config = handle->segmenterConfig] {
        try {
            handle->segment(session->llmTokenQueue, outQueue, config);
        }
        catch (...) {
            // nobody drains the token queue anymore: stop the LLM instead of letting it block on a full queue
            handle->llmBackend->cancel();
            session->llmTokenQueue.close();
            throw;
        }
    });
}

// -------------------- internal API ---------------------------

LlmvoiceHandle* createHandleWithBackends(std::unique_ptr<ILlmBackend> llmBackend, std::unique_ptr<ITtsBackend> ttsBackend, SegmentFunction segment) {
    if (!segment) {
        segment = [](BlockingQueue<std::string>& tokens, BlockingQueue<std::string>& segments, const SegmenterConfig& config) {
            Segmenter segmenter;
            segmenter.segment(tokens, segments, config);
        };
    }

    return new LlmvoiceHandle {
        .llmBackend = std::move(llmBackend),
        .ttsBackend = std::move(ttsBackend),
        .segment = std::move(segment)
    };
}

// -------------------- ABI implementation ---------------------

int llmvoiceSetLogFile(const char* pathUtf8) {
    return guarded([&] {
        setLogFile(pathUtf8 == nullptr ? "" : pathUtf8);
    }) ? 0 : 1;
}

LlmvoiceHandle* llmvoiceCreate(const LlmvoiceConfig* config) {
    LlmvoiceHandle* handle = nullptr;

    guarded([&] {
        if (config == nullptr) {
            throw std::invalid_argument("config must not be null");
        }

        GenerationType mode;
        switch (config->ttsMode) {
            case 0:
                mode = GenerationType::Base;
                break;
            case 1:
                mode = GenerationType::VoiceDesign;
                break;
            default:
                throw std::invalid_argument(std::format("unsupported TTS mode: {}", config->ttsMode));
        }

        const auto start = Clock::now();
        // named, so the LLM is always loaded first: the evaluation order of function arguments is unspecified
        std::unique_ptr<ILlmBackend> llmBackend = createLlamaCppBackend(config->llmModelPath, config->llmContextSize);
        std::unique_ptr<ITtsBackend> ttsBackend = createQwen3TtsBackend(config->ttsTalkerPath, config->ttsCodecPath, mode);
        handle = createHandleWithBackends(std::move(llmBackend), std::move(ttsBackend));
        // scripts/bench.sh parses the timings logged here, in llmvoiceWarmup, llmvoicePollText and LlamaCppBackend
        logLineToFile(std::format("[llmvoice] models loaded in {:.2f} s", secondsSince(start)));
    });

    return handle;
}

void llmvoiceDestroy(LlmvoiceHandle* handle) {
    if (handle == nullptr) {
        return;
    }

    guarded([&] { cancelSession(handle); });
    delete handle;
}

int llmvoiceWarmup(const LlmvoiceHandle* handle) {
    return guarded([&] {
        const auto start = Clock::now();
        handle->llmBackend->warmup();
        handle->ttsBackend->warmup();
        logLineToFile(std::format("[llmvoice] warmup took {:.2f} s", secondsSince(start)));
    }) ? 0 : 1;
}

int llmvoiceCreateLlmContext(const LlmvoiceHandle* handle, const char *systemPromptUtf8) {
    return llmvoiceCreateLlmContextWithHistory(handle, systemPromptUtf8, nullptr, 0);
}

int llmvoiceCreateLlmContextWithHistory(const LlmvoiceHandle* handle, const char* systemPromptUtf8,
                                        const LlmvoiceMessage* messages, const size_t messageCount) {
    return guarded([&] {
        if (systemPromptUtf8 == nullptr) {
            throw std::invalid_argument("system prompt must not be null");
        }
        if (messages == nullptr && messageCount > 0) {
            throw std::invalid_argument("messages must not be null if messageCount > 0");
        }

        // validated up front, so an invalid message leaves the current context untouched
        std::vector<ChatMessage> history;
        history.reserve(messageCount);
        for (size_t i = 0; i < messageCount; i++) {
            history.push_back(toChatMessage(messages[i].role, messages[i].contentUtf8));
        }

        handle->llmBackend->createFreshContext(systemPromptUtf8, history);
    }) ? 0 : 1;
}

int llmvoiceAddLlmMessage(const LlmvoiceHandle* handle, const int role, const char* contentUtf8) {
    return guarded([&] {
        requireNoSession(handle);
        handle->llmBackend->addMessage(toChatMessage(role, contentUtf8));
    }) ? 0 : 1;
}

int llmvoiceGetLlmMessageCount(const LlmvoiceHandle* handle, size_t* count) {
    return guarded([&] {
        if (count == nullptr) {
            throw std::invalid_argument("count must not be null");
        }
        requireNoSession(handle);
        *count = handle->llmBackend->messages().size();
    }) ? 0 : 1;
}

int llmvoiceGetLlmMessage(const LlmvoiceHandle* handle, const size_t index, LlmvoiceMessage* out) {
    return guarded([&] {
        if (out == nullptr) {
            throw std::invalid_argument("out must not be null");
        }
        requireNoSession(handle);

        const auto messages = handle->llmBackend->messages();
        if (index >= messages.size()) {
            throw std::out_of_range(std::format("message index {} out of range ({} messages)", index, messages.size()));
        }

        *out = {
            .role = static_cast<int>(messages[index].role),
            .contentUtf8 = messages[index].content.c_str()
        };
    }) ? 0 : 1;
}

int llmvoiceCreateTtsVoiceDesignContext(const LlmvoiceHandle* handle, const int64_t seed, const char *instructUtf8) {
    return guarded([&] {
        handle->ttsBackend->createVoiceDesignContext(seed, instructUtf8);
    }) ? 0 : 1;
}

int llmvoiceCreateTtsBaseContext(const LlmvoiceHandle* handle, const char* wavPath, const char* transcriptPath){
    return guarded([&] {
        if (wavPath == nullptr) {
            throw std::invalid_argument("wavPath must not be null");
        }
        handle->ttsBackend->createBaseContext(wavPath, transcriptPath == nullptr ? "" : transcriptPath);
    }) ? 0 : 1;
}

void llmvoiceSetSegmenterConfig(LlmvoiceHandle* handle, const size_t minSentenceLength, const size_t minSegmentLength) {
    handle->segmenterConfig = {
        .minSentenceLength = minSentenceLength,
        .minSegmentLength = minSegmentLength
    };
}

int llmvoiceSubmitPipeline(LlmvoiceHandle* handle, const char *promptUtf8, const bool noThink, const int maxTokens) {
    if (promptUtf8 == nullptr) {
        setError("prompt must not be null");
        return 1;
    }

    const bool ok = guarded([&] {
        PipelineSession* session = beginSession(handle);
        session->segment = true;
        session->syncTextToPcm = true;

        try {
            session->llmThread = startLlm(handle, session, promptUtf8, noThink, maxTokens);

            session->segmentThread = startSegmenter(handle, session, session->segmentsToTtsQueue);

            session->ttsThread = startWorker(session, "TTS", [handle, session] {
                try {
                    while (std::optional<std::string> next = session->segmentsToTtsQueue.pop()) {
                        // speak and output the segment simultaneously (basically "closed captioning"):
                        // llmvoicePollText releases it once PCM is polled up to where its audio starts
                        if (!session->segmentsOutPcmStart.push(session->pcmOut.totalWritten())
                            || !session->segmentsOutQueue.push(next.value())) {
                            return; // closed = cancelled
                        }

                        // {{tags}} are for whoever polls the text, not for the voice
                        if (next->contains("{{")) {
                            next = stripTags(next.value());
                            if (!hasSpeakableText(next.value())) {
                                continue;
                            }
                        }

                        handle->ttsBackend->synthesizeToBuffer(next.value(), session->pcmOut);
                    }
                }
                catch (...) {
                    // nobody drains the segments anymore: stop everything upstream instead of letting it block on full queues
                    handle->llmBackend->cancel();
                    session->llmTokenQueue.close();
                    session->segmentsToTtsQueue.close();
                    throw;
                }
            });
        }
        catch (...) {
            cancelSession(handle);
            throw;
        }
    });

    return ok ? 0 : 1;
}

 // ReSharper disable once CppUseInternalLinkage
int llmvoiceSubmitLlm(LlmvoiceHandle* handle, const char *promptUtf8, const bool segment, const bool noThink, const int maxTokens) {
    if (promptUtf8 == nullptr) {
        setError("prompt must not be null");
        return 1;
    }

    const bool ok = guarded([&] {
        PipelineSession* session = beginSession(handle);
        session->segment = segment;

        try {
            if (segment) {
                session->segmentThread = startSegmenter(handle, session, session->segmentsOutQueue);
            }

            session->llmThread = startLlm(handle, session, promptUtf8, noThink, maxTokens);
        }
        catch (...) {
            // a thread failed to start: don't leave the others running in a half-built session
            cancelSession(handle);
            throw;
        }
    });

    return ok ? 0 : 1;
}

int llmvoiceSubmitTts(LlmvoiceHandle* handle, const char *textUtf8) {
    if (textUtf8 == nullptr) {
        setError("text must not be null");
        return 1;
    }

    const bool ok = guarded([&] {
        PipelineSession* session = beginSession(handle);

        try {
            session->ttsThread = startWorker(session, "TTS", [handle, session, text = std::string(textUtf8)] {
                handle->ttsBackend->synthesizeToBuffer(text, session->pcmOut);
            });
        }
        catch (...) {
            cancelSession(handle);
            throw;
        }
    });

    return ok ? 0 : 1;
}

void llmvoiceCancel(LlmvoiceHandle* handle) {
    guarded([&] { cancelSession(handle); });
}

 // ReSharper disable once CppUseInternalLinkage
 // ReSharper disable once CppParameterMayBeConstPtrOrRef
size_t llmvoicePollText(LlmvoiceHandle* handle, char *dstUtf8, const size_t maxBytes) {
    if (!handle->session) {
        setError("No active session to poll");
        return 0;
    }

    PipelineSession& session = *handle->session;
    BlockingQueue<std::string>& queue = textOutputQueue(session);

    // gather first, cut afterwards: a raw token can end in the middle of a character that the next one completes
    std::string& text = session.unreadText;
    while (text.size() < maxBytes) {
        if (!session.pendingSegment) {
            std::string next;
            if (!queue.tryPop(next)) {
                break;
            }

            // pushed before the segment, so it is always there
            size_t pcmStart = 0;
            if (session.syncTextToPcm) {
                session.segmentsOutPcmStart.tryPop(pcmStart);
            }
            session.pendingSegment = { std::move(next), pcmStart };
        }

        if (session.syncTextToPcm) {
            // released once the first sample of its own audio is polled, or when no more audio will come (e.g. a segment without audio at the end)
            const bool audioStarted = session.pcmOut.totalRead() > session.pendingSegment->pcmStart;
            const bool noMoreAudio = session.runningWorkers.load(std::memory_order_acquire) == 0 && session.pcmOut.available() == 0;
            if (!audioStarted && !noMoreAudio) {
                break;
            }
            // logged here and not in llmvoicePollPcm, which must not block
            if (audioStarted && !session.llmTextStarted) {
                logLineToFile(std::format("[llmvoice] first audio after {:.2f} s", secondsSince(session.started)));
            }
        }

        if (session.segment && session.llmTextStarted) {
            text += ' ';
        }
        text += session.pendingSegment->text;
        session.pendingSegment.reset();
        session.llmTextStarted = true;
    }

    const size_t count = utf8PrefixLength(text, maxBytes);
    std::memcpy(dstUtf8, text.data(), count);
    text.erase(0, count);

    // generation can stop in the middle of a character (e.g. maxTokens): drop it, or the session would never be done
    // workers first, see isSessionDone
    if (session.runningWorkers.load(std::memory_order_acquire) == 0
        && !session.pendingSegment
        && queue.empty()
        && utf8PrefixLength(text, text.size()) == 0) {
        text.clear();
    }

    return count;
}

 // ReSharper disable once CppUseInternalLinkage
 // ReSharper disable once CppParameterMayBeConstPtrOrRef
size_t llmvoicePollReasoning(LlmvoiceHandle* handle, char* dstUtf8, const size_t maxBytes) {
    if (!handle->session) {
        setError("No active session to poll");
        return 0;
    }

    PipelineSession& session = *handle->session;
    std::lock_guard lock(session.reasoningMutex);

    // an incomplete character at the end stays: it does not count for llmvoiceIsDone, so there is no need to drop it
    const size_t count = utf8PrefixLength(session.reasoning, maxBytes);
    std::memcpy(dstUtf8, session.reasoning.data(), count);
    session.reasoning.erase(0, count);
    return count;
}

 // ReSharper disable once CppUseInternalLinkage
 // ReSharper disable once CppParameterMayBeConstPtrOrRef
size_t llmvoicePollPcm(LlmvoiceHandle* handle, float* dst, const size_t maxFrames) {
    if (!handle->session) {
        setError("No active session to poll");
        return 0;
    }

    return handle->session->pcmOut.read(dst, maxFrames);
}

bool llmvoiceIsThinking(const LlmvoiceHandle* handle) {
    return handle != nullptr && handle->llmBackend->isThinking();
}

 // ReSharper disable once CppUseInternalLinkage
 // ReSharper disable once CppParameterMayBeConstPtrOrRef
bool llmvoiceIsDone(LlmvoiceHandle* handle) {
    PipelineSession* session = handle->session.get();
    if (session == nullptr) {
        return true;
    }

    if (!isSessionDone(*session)) {
        return false;
    }

    // hand the outcome to the caller: empty if every stage succeeded
    std::lock_guard lock(session->errorMutex);
    setError(session->error);
    return true;
}

 // ReSharper disable once CppRedundantVoidArgumentList
const char* llmvoiceLastError(void) {
    return lastError.c_str();
}
