#ifdef _WIN32
#  define WIN32_LEAN_AND_MEAN
#  define NOMINMAX
#  include <windows.h>
#else
#  include <csignal>
#endif

#include <algorithm>
#include <array>
#include <atomic>
#include <charconv>
#include <chrono>
#include <cstdio>
#include <filesystem>
#include <iostream>
#include <miniaudio/miniaudio.h>
#include <mutex>
#include <optional>
#include <print>
#include <random>
#include <regex>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#include "llmvoice.h"
#include "helpers/FileTools.hpp"
#include "segmenter/ThinkFilter.hpp"

namespace {

constexpr std::string_view defaultModelsDir = "models";

/// @brief Model files below the models folder, as UTF-8 paths.
struct ModelPaths {
    std::string llm;
    std::string talkerVoiceDesign;
    std::string talkerBase;
    std::string codec;

    explicit ModelPaths(const std::filesystem::path& dir)
        : llm(toUtf8(dir / "Qwen3-4B-GGUF/Qwen3-4B-Q4_K_M.gguf")),
          talkerVoiceDesign(toUtf8(dir / "Qwen3-TTS-GGUF/qwen-talker-1.7b-voicedesign-Q4_K_M.gguf")),
          talkerBase(toUtf8(dir / "Qwen3-TTS-GGUF/qwen-talker-1.7b-base-Q4_K_M.gguf")),
          codec(toUtf8(dir / "Qwen3-TTS-GGUF/qwen-tokenizer-12hz-Q4_K_M.gguf")) {}

private:
    /// @brief The C API expects UTF-8, but path::string() returns the ANSI code page on Windows.
    static std::string toUtf8(const std::filesystem::path& path) {
        const std::u8string text = path.generic_u8string();
        return { text.begin(), text.end() };
    }
};

// the history is trimmed to 80% of the context, so a reply must fit in the remaining 20%
// (reasoning counts as reply: it can take thousands of tokens)
constexpr int llmContextSize = 32768;
constexpr int maxTokens = 6144;
constexpr int talkerBase = 0;
constexpr int talkerVoiceDesign = 1;

const std::filesystem::path logFile = "out/llmvoice.log";
const std::filesystem::path defaultVoiceDir = "out/voice";
constexpr std::string_view sampleWavName = "sample.wav";
constexpr std::string_view sampleTextName = "transcript.txt";
constexpr std::string_view instructName = "instruct.txt";

// ---------------------- Ctrl+C ----------------------

std::atomic<bool> interrupted { false };

#ifdef _WIN32
BOOL WINAPI consoleCtrlHandler(const DWORD type) {
    if (type == CTRL_C_EVENT || type == CTRL_BREAK_EVENT) {
        interrupted = true;
        return TRUE;
    }
    return FALSE;
}
#else
void sigintHandler(int) {
    interrupted = true;
}
#endif

/// @brief Ctrl+C sets `interrupted` instead of killing the process; a pending read of stdin fails.
void installInterruptHandler() {
#ifdef _WIN32
    SetConsoleCtrlHandler(consoleCtrlHandler, TRUE);
    SetConsoleCP(CP_UTF8);
    SetConsoleOutputCP(CP_UTF8);
#else
    struct sigaction action {};
    action.sa_handler = sigintHandler;
    sigemptyset(&action.sa_mask);
    action.sa_flags = 0; // no SA_RESTART: a blocking read of stdin returns
    sigaction(SIGINT, &action, nullptr);
#endif
}

// ---------------------- text helpers ----------------------

std::string trim(const std::string_view text) {
    const auto first = text.find_first_not_of(" \t\r\n");
    if (first == std::string_view::npos) {
        return {};
    }
    const auto last = text.find_last_not_of(" \t\r\n");
    return std::string(text.substr(first, last - first + 1));
}

/// @brief Paths dragged into a terminal come quoted.
std::string unquote(std::string text) {
    if (text.size() >= 2 && (text.front() == '"' || text.front() == '\'') && text.back() == text.front()) {
        return text.substr(1, text.size() - 2);
    }
    return text;
}

/// @brief One line from stdin, trimmed; nullopt on EOF or Ctrl+C.
std::optional<std::string> readLine(const std::string_view prompt) {
    std::print("{}", prompt);
    std::fflush(stdout);

    std::string line;
    if (!std::getline(std::cin, line) || interrupted) {
        return std::nullopt;
    }
    return trim(line);
}

std::optional<size_t> parseSize(const std::string_view text) {
    size_t value = 0;
    const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), value);
    if (error != std::errc() || end != text.data() + text.size()) {
        return std::nullopt;
    }
    return value;
}

/// @brief The spoken text: {{tags}} are shown, but never spoken.
std::string stripTags(const std::string& text) {
    static const std::regex tag(R"(\{\{\w+\}\})");
    return trim(std::regex_replace(text, tag, ""));
}

std::string_view roleName(const int role) {
    switch (role) {
        case LLMVOICE_ROLE_SYSTEM: return "system";
        case LLMVOICE_ROLE_USER: return "user";
        case LLMVOICE_ROLE_ASSISTANT: return "assistant";
        default: return "?";
    }
}

// ---------------------- TTS mode ----------------------

enum class TtsMode { Off, Base, VoiceDesign };

std::optional<TtsMode> parseTtsMode(const std::string_view text) {
    if (text == "off") return TtsMode::Off;
    if (text == "base") return TtsMode::Base;
    if (text == "voice-design") return TtsMode::VoiceDesign;
    return std::nullopt;
}

std::string_view toString(const TtsMode mode) {
    switch (mode) {
        case TtsMode::Off: return "off";
        case TtsMode::Base: return "base";
        case TtsMode::VoiceDesign: return "voice-design";
    }
    return "?";
}

// ---------------------- audio ----------------------

/// @brief Shared with the audio thread; must outlive the device.
struct PlaybackContext {
    /// @brief Held by the main thread while it replaces or destroys the session (submit, cancel, destroy),
    /// so the audio thread never polls a session that is being freed.
    std::mutex mutex;
    LlmvoiceHandle* handle = nullptr;

    /// @brief For /save-voice: the played PCM is also kept here.
    bool recording = false;
    std::vector<float> recorded;
};

/// @brief Runs on miniaudio's audio thread, consuming the PCM ring buffer.
// ReSharper disable once CppParameterMayBeConstPtrOrRef
void playbackCallback(ma_device* device, void* output, const void* /*input*/, const ma_uint32 frameCount) {
    auto* context = static_cast<PlaybackContext*>(device->pUserData);
    auto* out = static_cast<float*>(output);

    size_t got = 0;
    // never block the audio thread: if the main thread holds the lock, play silence for this period
    if (std::unique_lock lock(context->mutex, std::try_to_lock); lock.owns_lock() && context->handle != nullptr) {
        got = llmvoicePollPcm(context->handle, out, frameCount);
        if (context->recording) {
            context->recorded.insert(context->recorded.end(), out, out + got);
        }
    }
    std::fill(out + got, out + frameCount, 0.0f);
}

struct MonoWavEncoderContext {
    std::filesystem::path path;
    ma_encoder encoder;

    MonoWavEncoderContext(const std::filesystem::path& path, const ma_uint32 sampleRate) : path(path) {
        const ma_encoder_config config = ma_encoder_config_init(ma_encoding_format_wav, ma_format_s16, 1, sampleRate);
#ifdef _WIN32
        const ma_result initResult = ma_encoder_init_file_w(path.c_str(), &config, &encoder);
#else
        const ma_result initResult = ma_encoder_init_file(path.c_str(), &config, &encoder);
#endif

        if (initResult != MA_SUCCESS) {
            throw std::runtime_error(std::format("cannot open {}: {}", path.string(), ma_result_description(initResult)));
        }
    }

    // prevent copies (i.e. double file handle and uninit)
    MonoWavEncoderContext(const MonoWavEncoderContext&) = delete;

    ~MonoWavEncoderContext() {
        // finalize the sizes specified in the header
        ma_encoder_uninit(&encoder);
    }

    void writePcm(const std::span<const float> pcm) {
        std::vector<ma_int16> s16(pcm.size());
        ma_pcm_f32_to_s16(s16.data(), pcm.data(), pcm.size(), ma_dither_mode_none);

        ma_uint64 framesWritten = 0;
        if (const ma_result writeResult = ma_encoder_write_pcm_frames(&encoder, s16.data(), s16.size(), &framesWritten);
            writeResult != MA_SUCCESS || framesWritten != s16.size()
            ) {
            throw std::runtime_error(std::format("writing {} failed: {}", path.string(), ma_result_description(writeResult)));
        }
    }
};

// ---------------------- REPL ----------------------

/// @brief "thinking... 12s", updated in place while the model reasons.
class ThinkingIndicator {
    using Clock = std::chrono::steady_clock;

    std::optional<Clock::time_point> _start;
    long long _shownSeconds = -1;
    Clock::duration _total {};

public:
    /// @param show Whether to show it now; call regularly to update the time.
    void update(const bool show) {
        if (!show) {
            clear();
            return;
        }

        const auto now = Clock::now();
        if (!_start) {
            _start = now;
        }

        if (const auto seconds = std::chrono::duration_cast<std::chrono::seconds>(now - *_start).count();
            seconds != _shownSeconds) {
            std::print("\rthinking... {}s", seconds);
            std::fflush(stdout);
            _shownSeconds = seconds;
        }
    }

    /// @brief Removes it from the line, if shown.
    void clear() {
        if (!_start) {
            return;
        }

        _total += Clock::now() - *_start;
        _start.reset();
        _shownSeconds = -1;
        std::print("\r{:24}\r", "");
        std::fflush(stdout);
    }

    [[nodiscard]] long long totalSeconds() const {
        return std::chrono::duration_cast<std::chrono::seconds>(_total).count();
    }
};

constexpr std::string_view helpText = R"(Type a message to chat. Commands:
  /tts-mode <off|base|voice-design>  switch speech output; asks for the voice
  /add-system-message <message>      add a system message to the chat history
  /clear [system prompt]             clear the chat history, optionally with a new system prompt
  /history                           show the chat history
  /think <on|off>                    let the model reason before answering
  /segmenter <minSentence> <minSegment>  bytes before a sentence end counts / segments are merged
  /save-voice <dir> [text]           save the next reply (or speak <text>) as voice sample for base mode
  /help                              show this help
  /quit                              exit
Ctrl+C cancels a reply; at the prompt it exits.)";

class Repl {
public:
    explicit Repl(const std::filesystem::path& modelsDir) : models(modelsDir) {
        // ~60 s, so recording rarely reallocates on the audio thread
        playback.recorded.reserve(LLMVOICE_PCM_SAMPLE_RATE * 60);
    }

    Repl(const Repl&) = delete;

    ~Repl() {
        if (deviceStarted) {
            ma_device_uninit(&device);
        }
        destroyHandle();
    }

    /// @return The process exit code.
    int run() {
        std::filesystem::create_directories(logFile.parent_path());
        if (llmvoiceSetLogFile(logFile.string().c_str()) == 0) {
            std::println("model logs: {}", logFile.generic_string());
        }

        std::optional<TtsMode> startMode;
        while (!startMode) {
            const auto input = readLine("TTS mode [off/base/voice-design] (voice-design): ");
            if (!input) {
                return 0;
            }
            startMode = input->empty() ? TtsMode::VoiceDesign : parseTtsMode(*input);
            if (!startMode) {
                std::println("unknown mode: {}", *input);
            }
        }

        loadTalker(*startMode == TtsMode::Base ? talkerBase : talkerVoiceDesign);
        if (!setMode(*startMode)) {
            return 0;
        }

        std::println("{}\n", helpText);

        while (true) {
            interrupted = false;
            const auto line = readLine("> ");
            if (!line) {
                std::println();
                return 0;
            }
            if (line->empty()) {
                continue;
            }

            if (line->front() == '/') {
                if (!command(*line)) {
                    return 0;
                }
            }
            else {
                turn(Submit::Chat, *line);
            }
        }
    }

private:
    ModelPaths models;

    PlaybackContext playback; // declared before the device: outlives it
    ma_device device {};
    bool deviceStarted = false;
    std::chrono::milliseconds deviceTail { 0 };

    LlmvoiceHandle* handle = nullptr;
    int loadedTalker = -1;
    bool warmedUp = false;

    TtsMode mode = TtsMode::VoiceDesign;
    std::string systemPrompt = "default";
    bool noThink = false;
    size_t minSentenceLength = 24;
    size_t minSegmentLength = 60;

    // last voice settings, offered as defaults the next time
    std::string instruct;
    std::filesystem::path sampleWav = defaultVoiceDir / sampleWavName;

    // set by /save-voice: where the next spoken output is saved
    std::optional<std::filesystem::path> saveVoiceDir;

    /// @brief Prints the error of a failed call.
    static bool check(const int result, const std::string_view what) {
        if (result != 0) {
            std::println("{} failed: {}", what, llmvoiceLastError());
            return false;
        }
        return true;
    }

    void destroyHandle() {
        if (handle == nullptr) {
            return;
        }
        {
            std::lock_guard lock(playback.mutex);
            playback.handle = nullptr;
        }
        llmvoiceDestroy(handle);
        handle = nullptr;
    }

    /// @brief (Re)creates the handle if another talker model is needed; the chat history is carried over.
    /// @throws std::runtime_error if the models cannot be loaded.
    void loadTalker(const int talker) {
        if (handle != nullptr && loadedTalker == talker) {
            return;
        }

        std::vector<int> roles;
        std::vector<std::string> contents;
        if (handle != nullptr) {
            size_t count = 0;
            if (check(llmvoiceGetLlmMessageCount(handle, &count), "reading the chat history")) {
                for (size_t i = 0; i < count; i++) {
                    LlmvoiceMessage message {};
                    if (check(llmvoiceGetLlmMessage(handle, i, &message), "reading the chat history")) {
                        roles.push_back(message.role);
                        contents.emplace_back(message.contentUtf8);
                    }
                }
            }
        }
        destroyHandle();

        std::println("loading models...");
        const LlmvoiceConfig config {
            .llmModelPath = models.llm.c_str(),
            .llmContextSize = llmContextSize,
            .ttsTalkerPath = talker == talkerVoiceDesign ? models.talkerVoiceDesign.c_str() : models.talkerBase.c_str(),
            .ttsCodecPath = models.codec.c_str(),
            .ttsMode = talker
        };

        LlmvoiceHandle* created = llmvoiceCreate(&config);
        if (created == nullptr) {
            throw std::runtime_error(std::format("llmvoiceCreate failed: {}", llmvoiceLastError()));
        }
        handle = created;
        loadedTalker = talker;
        warmedUp = false;

        std::vector<LlmvoiceMessage> messages;
        for (size_t i = 0; i < contents.size(); i++) {
            messages.push_back({ .role = roles[i], .contentUtf8 = contents[i].c_str() });
        }
        if (llmvoiceCreateLlmContextWithHistory(handle, systemPrompt.c_str(), messages.data(), messages.size()) != 0) {
            throw std::runtime_error(std::format("llmvoiceCreateLlmContextWithHistory failed: {}", llmvoiceLastError()));
        }

        llmvoiceSetSegmenterConfig(handle, minSentenceLength, minSegmentLength);

        std::lock_guard lock(playback.mutex);
        playback.handle = handle;
    }

    /// @brief Asks for the voice of `target` until a valid one is given.
    /// @return false if the user quit (EOF / Ctrl+C).
    bool configureVoice(const TtsMode target) {
        while (true) {
            if (target == TtsMode::VoiceDesign) {
                const auto input = readLine(instruct.empty()
                    ? std::string("Voice instruct (e.g. \"An old man with a deep, calm voice.\"): ")
                    : std::format("Voice instruct [{}]: ", instruct));
                if (!input) {
                    return false;
                }
                const std::string chosen = input->empty() ? instruct : *input;
                if (chosen.empty()) {
                    continue;
                }

                const auto seedInput = readLine("Seed [random]: ");
                if (!seedInput) {
                    return false;
                }
                int64_t seed;
                if (seedInput->empty()) {
                    std::random_device rd;
                    seed = std::uniform_int_distribution<int64_t>(1, 1'000'000)(rd);
                }
                else if (const auto parsed = parseSize(*seedInput)) {
                    seed = static_cast<int64_t>(*parsed);
                }
                else {
                    std::println("not a number: {}", *seedInput);
                    continue;
                }

                if (check(llmvoiceCreateTtsVoiceDesignContext(handle, seed, chosen.c_str()), "setting the voice")) {
                    instruct = chosen;
                    std::println("voice seed: {}", seed);
                    return true;
                }
            }
            else {
                const auto wavInput = readLine(std::format("Voice sample WAV [{}]: ", sampleWav.generic_string()));
                if (!wavInput) {
                    return false;
                }
                const std::filesystem::path wav = wavInput->empty() ? sampleWav : std::filesystem::path(unquote(*wavInput));

                const std::filesystem::path defaultTranscript = wav.parent_path() / sampleTextName;
                const bool hasDefault = std::filesystem::exists(defaultTranscript);
                const auto transcriptInput = readLine(hasDefault
                    ? std::format("Transcript [{}, - = none]: ", defaultTranscript.generic_string())
                    : std::string("Transcript [none]: "));
                if (!transcriptInput) {
                    return false;
                }

                std::string transcript;
                if (transcriptInput->empty()) {
                    transcript = hasDefault ? defaultTranscript.string() : "";
                }
                else if (*transcriptInput != "-") {
                    transcript = unquote(*transcriptInput);
                }

                if (check(llmvoiceCreateTtsBaseContext(handle, wav.string().c_str(), transcript.c_str()), "setting the voice")) {
                    sampleWav = wav;
                    if (transcript.empty()) {
                        std::println("no transcript: cloning from the voice alone (lower fidelity)");
                    }
                    return true;
                }
            }
        }
    }

    void ensureDevice() {
        if (deviceStarted) {
            return;
        }

        ma_device_config deviceConfig = ma_device_config_init(ma_device_type_playback);
        deviceConfig.playback.format = ma_format_f32;
        deviceConfig.playback.channels = 1;
        deviceConfig.sampleRate = LLMVOICE_PCM_SAMPLE_RATE; // miniaudio resamples if the device runs at another rate
        deviceConfig.dataCallback = playbackCallback;
        deviceConfig.pUserData = &playback;

        if (const ma_result result = ma_device_init(nullptr, &deviceConfig, &device); result != MA_SUCCESS) {
            throw std::runtime_error(std::format("ma_device_init failed: {}", ma_result_description(result)));
        }
        if (const ma_result result = ma_device_start(&device); result != MA_SUCCESS) {
            ma_device_uninit(&device);
            throw std::runtime_error(std::format("ma_device_start failed: {}", ma_result_description(result)));
        }
        deviceStarted = true;

        // audio still buffered in the device once the ring buffer is drained
        const auto& out = device.playback;
        deviceTail = std::chrono::milliseconds(
            1000ull * out.internalPeriods * out.internalPeriodSizeInFrames / out.internalSampleRate + 50);
    }

    /// @return false if the user quit while being asked for the voice.
    bool setMode(const TtsMode target) {
        if (target == TtsMode::Off) {
            mode = target;
            saveVoiceDir.reset();
            std::println("tts mode: off");
            return true;
        }

        loadTalker(target == TtsMode::Base ? talkerBase : talkerVoiceDesign);
        if (!configureVoice(target)) {
            return false;
        }
        mode = target;
        ensureDevice();

        if (!warmedUp) {
            std::println("warming up...");
            warmedUp = check(llmvoiceWarmup(handle), "warmup");
        }
        std::println("tts mode: {}", toString(mode));
        return true;
    }

    enum class Submit { Chat, Speak };

    /// @brief Submits `input` and prints the output until it is done or Ctrl+C cancels it.
    void turn(const Submit submit, const std::string& input) {
        interrupted = false;
        const bool speaking = mode != TtsMode::Off;
        const bool record = speaking && saveVoiceDir.has_value();

        int result;
        {
            std::lock_guard lock(playback.mutex);
            playback.recorded.clear();
            playback.recording = record;

            if (submit == Submit::Speak) {
                result = llmvoiceSubmitTts(handle, input.c_str());
            }
            else if (speaking) {
                result = llmvoiceSubmitPipeline(handle, input.c_str(), noThink, maxTokens);
            }
            else {
                result = llmvoiceSubmitLlm(handle, input.c_str(), false, noThink, maxTokens);
            }

            if (result != 0) {
                playback.recording = false;
            }
        }
        if (!check(result, "submit")) {
            saveVoiceDir.reset();
            return;
        }

        std::string text; // what was shown, i.e. without reasoning
        std::array<char, 256> buffer {};
        bool cancelled = false;
        bool atLineStart = true;

        // off mode reads the raw LLM stream, so reasoning is removed here, as the segmenter does for speech
        ThinkFilter thinkFilter;
        ThinkingIndicator indicator;

        const auto show = [&](std::string_view piece) {
            if (text.empty()) {
                // the answer follows the reasoning block after blank lines
                piece.remove_prefix(std::min(piece.find_first_not_of(" \r\n"), piece.size()));
            }
            if (piece.empty()) {
                return;
            }

            indicator.clear();
            text += piece;
            atLineStart = piece.back() == '\n';
            std::print("{}", piece);
            std::fflush(stdout);
        };

        while (!llmvoiceIsDone(handle)) {
            if (interrupted.exchange(false)) {
                std::lock_guard lock(playback.mutex);
                llmvoiceCancel(handle);
                cancelled = true;
                break;
            }

            // only on an empty line, as it is redrawn in place
            indicator.update(llmvoiceIsThinking(handle) && atLineStart);

            const size_t written = llmvoicePollText(handle, buffer.data(), buffer.size());
            if (written == 0) {
                // polling is non-blocking: wait a bit instead of spinning while nothing is ready
                std::this_thread::sleep_for(std::chrono::milliseconds(10));
                continue;
            }

            const std::string_view piece(buffer.data(), written);
            if (speaking) {
                show(piece);
            }
            else {
                std::string visible;
                thinkFilter.feed(piece, visible);
                show(visible);
            }
        }

        if (!speaking && !cancelled) {
            std::string rest;
            thinkFilter.finish(rest);
            show(rest);
        }
        indicator.clear();

        // llmvoiceIsDone leaves the session's outcome in llmvoiceLastError
        const std::string error = cancelled ? "" : llmvoiceLastError();
        if (cancelled) {
            std::print("{}[cancelled]", text.empty() ? "" : " ");
        }
        else if (error.empty() && text.empty() && submit == Submit::Chat) {
            if (const long long seconds = indicator.totalSeconds(); seconds > 0) {
                std::print("[no answer after {}s of reasoning - token limit reached?]", seconds);
            }
            else {
                std::print("[no answer]");
            }
        }
        std::println();
        if (!error.empty()) {
            std::println("error: {}", error);
        }

        if (speaking && !cancelled) {
            std::this_thread::sleep_for(deviceTail);
        }

        {
            std::lock_guard lock(playback.mutex);
            playback.recording = false;
        }

        if (record) {
            if (cancelled || !error.empty()) {
                std::println("voice not saved");
            }
            else {
                saveVoice(submit == Submit::Speak ? input : text);
            }
            saveVoiceDir.reset();
        }
    }

    void saveVoice(const std::string& spokenText) {
        // the audio thread is no longer recording, so `recorded` is ours
        if (playback.recorded.empty()) {
            std::println("no audio was generated, voice not saved");
            return;
        }

        try {
            const std::filesystem::path& dir = *saveVoiceDir;
            std::filesystem::create_directories(dir);

            const std::filesystem::path wavOut = dir / sampleWavName;
            {
                MonoWavEncoderContext wav(wavOut, LLMVOICE_PCM_SAMPLE_RATE);
                wav.writePcm(playback.recorded);
            }
            writeFileText((dir / sampleTextName).string(), stripTags(spokenText));
            if (mode == TtsMode::VoiceDesign) {
                writeFileText((dir / instructName).string(), instruct);
            }
            std::println("voice saved to {} (use it with /tts-mode base)", dir.generic_string());
        }
        catch (const std::exception& ex) {
            std::println("saving the voice failed: {}", ex.what());
        }
    }

    void printHistory() const {
        size_t count = 0;
        if (!check(llmvoiceGetLlmMessageCount(handle, &count), "reading the chat history")) {
            return;
        }
        std::println("[system prompt] {}", systemPrompt);
        for (size_t i = 0; i < count; i++) {
            LlmvoiceMessage message {};
            if (!check(llmvoiceGetLlmMessage(handle, i, &message), "reading the chat history")) {
                return;
            }
            std::println("[{}] {}", roleName(message.role), message.contentUtf8);
        }
    }

    /// @return false to quit.
    bool command(const std::string& line) {
        const auto split = line.find_first_of(" \t");
        const std::string name = line.substr(1, split == std::string::npos ? std::string::npos : split - 1);
        const std::string args = split == std::string::npos ? "" : trim(std::string_view(line).substr(split));

        if (name == "quit" || name == "exit") {
            return false;
        }
        if (name == "help") {
            std::println("{}", helpText);
        }
        else if (name == "tts-mode") {
            const auto target = parseTtsMode(args);
            if (!target) {
                std::println("usage: /tts-mode <off|base|voice-design>");
                return true;
            }
            return setMode(*target);
        }
        else if (name == "add-system-message") {
            if (args.empty()) {
                std::println("usage: /add-system-message <message>");
            }
            else if (check(llmvoiceAddLlmMessage(handle, LLMVOICE_ROLE_SYSTEM, args.c_str()), "adding the message")) {
                std::println("system message added");
            }
        }
        else if (name == "clear") {
            const std::string prompt = args.empty() ? systemPrompt : args;
            if (check(llmvoiceCreateLlmContext(handle, prompt.c_str()), "clearing the chat")) {
                systemPrompt = prompt;
                std::println("chat cleared, system prompt: {}", systemPrompt);
            }
        }
        else if (name == "history") {
            printHistory();
        }
        else if (name == "think") {
            if (args == "on" || args == "off") {
                noThink = args == "off";
                std::println("thinking: {}", args);
            }
            else {
                std::println("usage: /think <on|off>");
            }
        }
        else if (name == "segmenter") {
            const auto space = args.find_first_of(" \t");
            const auto first = parseSize(args.substr(0, space));
            const auto second = space == std::string::npos ? std::nullopt : parseSize(trim(args.substr(space)));
            if (!first || !second) {
                std::println("usage: /segmenter <minSentence> <minSegment>  (now {} {})", minSentenceLength, minSegmentLength);
            }
            else {
                minSentenceLength = *first;
                minSegmentLength = *second;
                llmvoiceSetSegmenterConfig(handle, minSentenceLength, minSegmentLength);
                std::println("segmenter: {} {}", minSentenceLength, minSegmentLength);
            }
        }
        else if (name == "save-voice") {
            if (mode == TtsMode::Off) {
                std::println("switch on speech first (/tts-mode)");
                return true;
            }
            if (args.empty()) {
                std::println("usage: /save-voice <dir> [text]");
                return true;
            }

            const auto space = args.find_first_of(" \t");
            saveVoiceDir = unquote(args.substr(0, space));
            const std::string text = space == std::string::npos ? "" : trim(args.substr(space));
            if (text.empty()) {
                std::println("the next reply is saved to {}", saveVoiceDir->generic_string());
            }
            else {
                turn(Submit::Speak, text);
            }
        }
        else {
            std::println("unknown command: /{} (see /help)", name);
        }
        return true;
    }
};

} // namespace

int main(const int argc, const char* const* argv) {
    const std::string_view argument = argc > 1 ? argv[1] : defaultModelsDir;
    const bool help = argument == "-h" || argument == "--help";
    if (help || argc > 2 || argument.empty() || argument.front() == '-') {
        std::println(help ? stdout : stderr,
            "usage: llmvoice_cpp [models folder]   (default: {}, in the working directory)", defaultModelsDir);
        return help ? 0 : 2;
    }

    installInterruptHandler();

    try {
        Repl repl { std::filesystem::path(argument) };
        return repl.run();
    }
    catch (const std::exception& ex) {
        std::println(stderr, "fatal: {}", ex.what());
        return 1;
    }
}
