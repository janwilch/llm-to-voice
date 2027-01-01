#pragma once

#include "llm/ILlmBackend.hpp"
#include "llmvoice.h"
#include "segmenter/Segmenter.hpp"
#include "threading/BlockingQueue.hpp"
#include "tts/ITtsBackend.hpp"

#include <functional>
#include <memory>
#include <string>

/// @brief Turns LLM tokens (first queue) into segments (second queue). Must close the second queue on every exit path.
using SegmentFunction = std::function<void(BlockingQueue<std::string>&, BlockingQueue<std::string>&, const SegmenterConfig&)>;

/// @brief Creates a handle around existing stages, e.g. fakes in tests. Not part of the C API and not exported.
/// @param segment Replaces the segmenter; empty = the regular one.
/// @return Freed with `llmvoiceDestroy`, like any other handle.
LlmvoiceHandle* createHandleWithBackends(std::unique_ptr<ILlmBackend> llmBackend, std::unique_ptr<ITtsBackend> ttsBackend, SegmentFunction segment = {});
