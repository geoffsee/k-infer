#include "scheduler.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <climits>
#include <cmath>
#include <condition_variable>
#include <deque>
#include <exception>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <utility>
#include <vector>

namespace kinfer::libllama {
namespace {
using Clock = std::chrono::steady_clock;
// Set only while a scheduler's worker is inside Run(); thread IDs can be reused after join.
thread_local const void* running_worker = nullptr;
struct WorkerMarker {
  explicit WorkerMarker(const void* owner) { running_worker = owner; }
  ~WorkerMarker() { running_worker = nullptr; }
};
struct CompletionScope;
thread_local const CompletionScope* completion_scope = nullptr;
struct CompletionScope {
  const void* scheduler;
  const CompletionScope* previous = completion_scope;
  explicit CompletionScope(const void* owner) : scheduler(owner) { completion_scope = this; }
  ~CompletionScope() { completion_scope = previous; }
};

bool CompletingScheduler(const void* scheduler) {
  for (auto* scope = completion_scope; scope; scope = scope->previous)
    if (scope->scheduler == scheduler) return true;
  return false;
}

double Ms(Clock::time_point from, Clock::time_point to) {
  return std::chrono::duration<double, std::milli>(to - from).count();
}

// Mirrors llama.cpp's internal LLAMA_MAX_SEQ; context creation enforces the real limit.
constexpr int kMaxSequences = 256;

using SamplerPtr = std::unique_ptr<llama_sampler, decltype(&llama_sampler_free)>;

struct Request {
  std::vector<llama_token> tokens;
  int max_tokens = 0;
  float temperature = 0;
  GenerationCallbacks callbacks;
  size_t bytes = 0;
  int reserved = 0;
  int seq_id = -1;
  uint64_t admission_order = 0;
  Clock::time_point enqueued{};
  Clock::time_point admitted{};
};

struct Sequence {
  std::unique_ptr<Request> request;
  SamplerPtr sampler{nullptr, llama_sampler_free};
  int prefilled = 0;
  bool decoding = false;
  llama_token next = LLAMA_TOKEN_NULL;
  int generated = 0;
  int steps = 0;
  int batch_index = -1;
  int peak_active = 0;
  std::string reply;
  bool prefill_started = false;
  Clock::time_point first_prefill{};
  Clock::time_point first_token{};
  bool has_first_token = false;
};

GenerationOutcome Failure(Status status, std::string message) {
  GenerationOutcome outcome;
  outcome.status = status;
  outcome.message = std::move(message);
  return outcome;
}

// Recovery and shutdown paths must still complete a request when memory is exhausted, so
// the message is best-effort and the outcome itself never throws.
GenerationOutcome FallbackFailure(Status status, const char* message) noexcept {
  GenerationOutcome outcome;
  outcome.status = status;
  try {
    outcome.message = message;
  } catch (...) {
  }
  return outcome;
}

void Complete(GenerationCallbacks& callbacks, GenerationOutcome&& outcome) {
  if (callbacks.on_complete) callbacks.on_complete(std::move(outcome));
}

bool IsCancelled(const GenerationCallbacks& callbacks) {
  return callbacks.cancelled && callbacks.cancelled();
}
}  // namespace

const char* StatusName(Status status) {
  switch (status) {
    case Status::Ok: return "ok";
    case Status::InvalidArgument: return "invalid_argument";
    case Status::Unavailable: return "unavailable";
    case Status::Cancelled: return "cancelled";
    case Status::Internal: return "internal";
  }
  return "unknown";
}

int SchedulerConfig::ResolvedContextTokens() const {
  if (context_tokens > 0) return context_tokens;
  const long long total =
      static_cast<long long>(max_sequence_tokens) * max_active_sequences;
  return total > INT_MAX ? INT_MAX : static_cast<int>(total);
}

std::string SchedulerConfig::Validate() const {
  if (max_active_sequences < 1 || max_active_sequences > kMaxSequences)
    return "max_active_sequences must be between 1 and " +
           std::to_string(kMaxSequences);
  if (max_queued_requests < 0) return "max_queued_requests must be >= 0";
  if (max_sequence_tokens < 1)
    return "max_sequence_tokens must be positive";
  if (context_tokens < 0) return "context_tokens must be >= 0";
  if (ResolvedContextTokens() < max_sequence_tokens)
    return "context_tokens (" + std::to_string(ResolvedContextTokens()) +
           ") must be >= max_sequence_tokens (" +
           std::to_string(max_sequence_tokens) + ")";
  if (batch_tokens < max_active_sequences)
    return "batch_tokens (" + std::to_string(batch_tokens) +
           ") must be >= max_active_sequences (" +
           std::to_string(max_active_sequences) +
           ") so every active sequence can decode in one batch";
  return {};
}

struct Scheduler::Impl {
  llama_model* model;
  const llama_vocab* vocab;
  SchedulerConfig config;
  int context = 0;
  std::unique_ptr<llama_context, decltype(&llama_free)> ctx{nullptr, llama_free};
  std::unique_ptr<llama_batch_ext, decltype(&llama_batch_ext_free)> batch{
      nullptr, llama_batch_ext_free};

  mutable std::mutex mu;
  std::condition_variable cv;
  bool stopping = false;
  std::deque<std::unique_ptr<Request>> queue;
  // Construct deque storage before accepting work, not during low-memory shutdown.
  std::deque<std::unique_ptr<Request>> shutdown_queue;
  std::vector<std::unique_ptr<Request>> admitted;
  std::vector<int> free_seq_ids;
  int reserved_tokens = 0;
  size_t queued_bytes = 0;
  int claimed = 0;
  int peak_claimed = 0;
  uint64_t admissions = 0;
  uint64_t completed = 0;

  // Owned by the worker thread while it runs.
  std::vector<std::unique_ptr<Sequence>> active;
  size_t prefill_rotation = 0;
  std::thread worker;
  std::once_flag stop_once;

  Impl(llama_model* m, const SchedulerConfig& c) : model(m), config(c) {
    if (!model) throw std::invalid_argument("A loaded llama model is required");
    if (auto error = config.Validate(); !error.empty())
      throw std::invalid_argument(error);
    vocab = llama_model_get_vocab(model);
    context = config.ResolvedContextTokens();
    auto params = llama_context_default_params();
    params.n_ctx = static_cast<uint32_t>(context);
    params.n_batch = static_cast<uint32_t>(config.batch_tokens);
    params.n_ubatch = static_cast<uint32_t>(config.batch_tokens);
    params.n_seq_max = static_cast<uint32_t>(config.max_active_sequences);
    // One shared KV pool: any sequence may use up to the whole context, and
    // admission keeps the sum of reservations within it.
    params.kv_unified = true;
    ctx.reset(llama_init_from_model(model, params));
    if (!ctx) throw std::runtime_error("Could not create llama context");
    const auto n_ctx = static_cast<int64_t>(llama_n_ctx(ctx.get()));
    const auto n_ctx_seq = static_cast<int64_t>(llama_n_ctx_seq(ctx.get()));
    const auto n_seq = static_cast<int64_t>(llama_n_seq_max(ctx.get()));
    const auto n_batch = static_cast<int64_t>(llama_n_batch(ctx.get()));
    if (n_seq != config.max_active_sequences || n_ctx < context ||
        n_ctx_seq < config.max_sequence_tokens || n_batch < config.batch_tokens)
      throw std::runtime_error(
          "llama context does not provide the configured capacity: requested "
          "context_tokens=" + std::to_string(context) +
          " max_sequence_tokens=" + std::to_string(config.max_sequence_tokens) +
          " max_active_sequences=" + std::to_string(config.max_active_sequences) +
          " batch_tokens=" + std::to_string(config.batch_tokens) +
          "; got n_ctx=" + std::to_string(n_ctx) +
          " n_ctx_seq=" + std::to_string(n_ctx_seq) +
          " n_seq_max=" + std::to_string(n_seq) +
          " n_batch=" + std::to_string(n_batch));
    batch.reset(llama_batch_ext_init(ctx.get()));
    if (!batch) throw std::runtime_error("Could not create llama batch");
    for (int id = config.max_active_sequences - 1; id >= 0; --id)
      free_seq_ids.push_back(id);
    admitted.reserve(config.max_active_sequences);
    active.reserve(config.max_active_sequences);
    worker = std::thread([this] { Run(); });
  }

  ~Impl() { Stop(); }

  void CompleteRequest(GenerationCallbacks& callbacks, GenerationOutcome&& outcome) {
    CompletionScope scope(this);
    Complete(callbacks, std::move(outcome));
  }

  void Submit(const std::string& prompt, std::optional<int> limit, float temperature,
              GenerationCallbacks callbacks) {
    const auto enqueued = Clock::now();
    if ((limit && *limit <= 0) || !std::isfinite(temperature) || temperature < 0)
      return CompleteRequest(callbacks, Failure(Status::InvalidArgument,
                                         "Expected positive MAX_TOKENS and "
                                         "finite nonnegative TEMPERATURE"));
    if (prompt.size() > INT32_MAX)
      return CompleteRequest(callbacks, Failure(Status::InvalidArgument,
                                         "Prompt is too large to tokenize"));
    auto request = std::make_unique<Request>();
    request->tokens.resize(config.max_sequence_tokens);
    const int n = llama_tokenize(vocab, prompt.data(),
                                 static_cast<int32_t>(prompt.size()),
                                 request->tokens.data(),
                                 static_cast<int32_t>(request->tokens.size()),
                                 true, true);
    if (n <= 0 || n >= config.max_sequence_tokens ||
        (limit && *limit > config.max_sequence_tokens - n))
      return CompleteRequest(callbacks,
                      Failure(Status::InvalidArgument,
                              "Prompt and MAX_TOKENS exceed context capacity"));
    request->tokens.resize(n);
    request->tokens.shrink_to_fit();
    request->max_tokens = limit.value_or(config.max_sequence_tokens - n);
    request->temperature = temperature;
    request->reserved = n + request->max_tokens;
    request->bytes = sizeof(Request) + request->tokens.size() * sizeof(llama_token);
    request->enqueued = enqueued;
    request->callbacks = std::move(callbacks);

    const Request* mine = request.get();
    std::unique_ptr<Request> rejected;
    std::string reason;
    {
      std::lock_guard<std::mutex> lock(mu);
      if (stopping) {
        rejected = std::move(request);
        reason = "The model is unloading";
      } else {
        queue.push_back(std::move(request));
        queued_bytes += queue.back()->bytes;
        AdmitLocked();
        if (!queue.empty() && queue.back().get() == mine &&
            (static_cast<int>(queue.size()) > config.max_queued_requests ||
             queued_bytes > config.max_queued_bytes)) {
          // Only the request just added can be over the limit; earlier ones
          // were within it when they arrived.
          rejected = std::move(queue.back());
          queue.pop_back();
          queued_bytes -= rejected->bytes;
          reason = "Server is at capacity: " + std::to_string(claimed) +
                   " active and " + std::to_string(queue.size()) +
                   " queued requests";
        }
      }
    }
    cv.notify_one();
    if (rejected)
      CompleteRequest(rejected->callbacks, Failure(Status::Unavailable, reason));
  }

  // Strict FIFO: the head waits for capacity and later requests never pass it.
  void AdmitLocked() {
    const auto now = Clock::now();
    while (!queue.empty() && !free_seq_ids.empty() &&
           queue.front()->reserved <= context - reserved_tokens) {
      admitted.reserve(admitted.size() + 1);
      auto request = std::move(queue.front());
      queue.pop_front();
      queued_bytes -= request->bytes;
      request->seq_id = free_seq_ids.back();
      free_seq_ids.pop_back();
      reserved_tokens += request->reserved;
      request->admitted = now;
      request->admission_order = ++admissions;
      ++claimed;
      peak_claimed = std::max(peak_claimed, claimed);
      admitted.push_back(std::move(request));
    }
  }

  void ReleaseSlot(const Request& request) {
    std::lock_guard<std::mutex> lock(mu);
    free_seq_ids.push_back(request.seq_id);
    reserved_tokens -= request.reserved;
    --claimed;
    ++completed;
    if (!stopping) AdmitLocked();
  }

  void Finish(std::unique_ptr<Sequence> seq, GenerationOutcome&& outcome) {
    auto& request = *seq->request;
    const auto now = Clock::now();
    // Only this sequence's cells are removed; other sequences keep theirs.
    if (!llama_memory_seq_rm(llama_get_memory(ctx.get()), request.seq_id, -1, -1))
      outcome = FallbackFailure(Status::Internal, "llama could not remove sequence state");
    auto& m = outcome.metrics;
    m.prompt_tokens = static_cast<int>(request.tokens.size());
    m.generated_tokens = seq->generated;
    m.decode_steps = seq->steps;
    m.reserved_tokens = request.reserved;
    m.peak_active_sequences = seq->peak_active;
    m.admission_order = request.admission_order;
    m.queue_ms = Ms(request.enqueued, request.admitted);
    m.total_ms = Ms(request.enqueued, now);
    m.enqueue_at_ms = Ms(Clock::time_point{}, request.enqueued);
    m.admission_at_ms = Ms(Clock::time_point{}, request.admitted);
    m.completion_at_ms = Ms(Clock::time_point{}, now);
    if (seq->has_first_token) {
      m.ttft_ms = Ms(request.enqueued, seq->first_token);
      m.decode_ttft_ms = Ms(request.admitted, seq->first_token);
      m.first_token_at_ms = Ms(Clock::time_point{}, seq->first_token);
      m.prefill_ms = Ms(seq->first_prefill, seq->first_token);
      m.decode_ms = Ms(seq->first_token, now);
    }
    if (outcome.status == Status::Ok) outcome.reply = std::move(seq->reply);
    seq->sampler.reset();
    ReleaseSlot(request);
    CompleteRequest(request.callbacks, std::move(outcome));
  }

  void Activate(std::unique_ptr<Request>& request) {
    // All potentially throwing allocations happen while fresh still owns request.
    active.reserve(active.size() + 1);
    auto seq = std::make_unique<Sequence>();
    seq->sampler.reset(llama_sampler_chain_init(llama_sampler_chain_default_params()));
    if (request->temperature > 0) {
      llama_sampler_chain_add(seq->sampler.get(),
                              llama_sampler_init_temp(request->temperature));
      llama_sampler_chain_add(seq->sampler.get(),
                              llama_sampler_init_dist(LLAMA_DEFAULT_SEED));
    } else {
      llama_sampler_chain_add(seq->sampler.get(), llama_sampler_init_greedy());
    }
    seq->request = std::move(request);
    active.push_back(std::move(seq));
  }

  void FinishWhere(Status status, const char* message,
                   const std::function<bool(const Sequence&)>& match) {
    for (size_t i = 0; i < active.size();) {
      if (match(*active[i])) {
        auto seq = std::move(active[i]);
        active.erase(active.begin() + static_cast<long>(i));
        Finish(std::move(seq), FallbackFailure(status, message));
      } else {
        ++i;
      }
    }
  }

  void AddToken(Sequence& seq, llama_token token, llama_pos position, bool output) {
    const int index = llama_batch_ext_add_token(batch.get(), seq.request->seq_id, token);
    if (index < 0 || !llama_batch_ext_set_pos(batch.get(), index, &position) ||
        (output && !llama_batch_ext_set_output_logits(batch.get(), index, true)))
      throw std::runtime_error("Could not populate llama batch");
    if (output) seq.batch_index = index;
  }

  // Decode tokens first (one per decoding sequence), then share the remaining
  // budget between prefilling sequences, rotating who goes first.
  bool BuildBatch() {
    llama_batch_ext_clear(batch.get());
    int budget = config.batch_tokens;
    std::vector<Sequence*> prefilling;
    for (auto& seq : active) {
      seq->batch_index = -1;
      if (seq->decoding) {
        const auto n = static_cast<llama_pos>(seq->request->tokens.size());
        AddToken(*seq, seq->next, n + seq->generated - 1, true);
        --budget;
      } else {
        prefilling.push_back(seq.get());
      }
    }
    if (!prefilling.empty() && budget > 0) {
      const size_t k = prefilling.size();
      const size_t first = prefill_rotation++ % k;
      std::vector<int> share(k, 0);
      int remaining = budget;
      // Equal shares, then hand out leftovers in rotation order.
      for (int pass = 0; pass < 2 && remaining > 0; ++pass) {
        const int each = pass == 0 ? std::max(1, budget / static_cast<int>(k)) : remaining;
        for (size_t j = 0; j < k && remaining > 0; ++j) {
          const size_t i = (first + j) % k;
          auto* seq = prefilling[i];
          const int left = static_cast<int>(seq->request->tokens.size()) -
                           seq->prefilled - share[i];
          const int take = std::min({each, left, remaining});
          share[i] += take;
          remaining -= take;
        }
      }
      const auto now = Clock::now();
      for (size_t i = 0; i < k; ++i) {
        auto* seq = prefilling[i];
        if (share[i] == 0) continue;
        if (!seq->prefill_started) {
          seq->prefill_started = true;
          seq->first_prefill = now;
        }
        const int n = static_cast<int>(seq->request->tokens.size());
        for (int t = 0; t < share[i]; ++t) {
          const int pos = seq->prefilled + t;
          AddToken(*seq, seq->request->tokens[pos], pos, pos == n - 1);
        }
        seq->prefilled += share[i];
      }
    }
    return budget < config.batch_tokens || !prefilling.empty();
  }

  std::string Piece(llama_token token) {
    char piece[256];
    int len = llama_token_to_piece(vocab, token, piece, sizeof(piece), 0, true);
    if (len >= 0) return std::string(piece, len);
    std::string large(-len, '\0');
    len = llama_token_to_piece(vocab, token, large.data(),
                               static_cast<int32_t>(large.size()), 0, true);
    if (len < 0) throw std::runtime_error("Token decoding failed");
    large.resize(len);
    return large;
  }

  void Sample() {
    for (size_t i = 0; i < active.size();) {
      auto& seq = *active[i];
      if (seq.batch_index < 0) {
        ++i;
        continue;
      }
      const llama_token token =
          llama_sampler_sample(seq.sampler.get(), ctx.get(), seq.batch_index);
      if (seq.has_first_token) {
        ++seq.steps;
      } else {
        seq.has_first_token = true;
        // After sampling, which may synchronize on logits and follows earlier callbacks.
        seq.first_token = Clock::now();
      }
      bool done = llama_vocab_is_eog(vocab, token);
      if (!done) {
        auto piece = Piece(token);
        if (seq.request->callbacks.on_token) seq.request->callbacks.on_token(piece);
        seq.reply += piece;
        done = ++seq.generated == seq.request->max_tokens;
      }
      if (done) {
        auto finished = std::move(active[i]);
        active.erase(active.begin() + static_cast<long>(i));
        Finish(std::move(finished), GenerationOutcome{});
        continue;
      }
      seq.decoding = true;
      seq.next = token;
      ++i;
    }
  }

  void Step() {
    std::vector<std::unique_ptr<Request>> fresh;
    std::vector<std::unique_ptr<Request>> cancelled;
    // Entries are reset once completed or activated, so recovery finishes only the rest.
    try {
      // Swapping must leave admitted with its fixed-capacity storage so releasing
      // a slot never has to allocate while already handling another failure.
      fresh.reserve(config.max_active_sequences);
      {
        std::lock_guard<std::mutex> lock(mu);
        cancelled.reserve(queue.size());
        fresh.swap(admitted);
        for (auto it = queue.begin(); it != queue.end();) {
          if (IsCancelled((*it)->callbacks)) {
            cancelled.push_back(std::move(*it));
            queued_bytes -= cancelled.back()->bytes;
            it = queue.erase(it);
          } else {
            ++it;
          }
        }
        // A cancelled head may have been blocking smaller requests behind it.
        if (!cancelled.empty()) AdmitLocked();
      }
      for (auto& request : cancelled) {
        auto outcome = FallbackFailure(Status::Cancelled, "Request was cancelled");
        outcome.metrics.prompt_tokens = static_cast<int>(request->tokens.size());
        outcome.metrics.queue_ms = outcome.metrics.total_ms =
            Ms(request->enqueued, Clock::now());
        CompleteRequest(request->callbacks, std::move(outcome));
        request.reset();
      }
      for (auto& request : fresh) Activate(request);
    } catch (...) {
      for (auto& request : fresh) {
        if (!request) continue;
        ReleaseSlot(*request);
        CompleteRequest(request->callbacks, Failure(Status::Internal, {}));
      }
      for (auto& request : cancelled)
        if (request) CompleteRequest(request->callbacks, Failure(Status::Internal, {}));
      throw;
    }
    {
      std::lock_guard<std::mutex> lock(mu);
      if (stopping) return;
    }
    FinishWhere(Status::Cancelled, "Request was cancelled",
                [](const Sequence& seq) { return IsCancelled(seq.request->callbacks); });
    {
      std::lock_guard<std::mutex> lock(mu);
      if (stopping) return;
    }
    if (active.empty()) return;
    for (auto& seq : active)
      seq->peak_active = std::max(seq->peak_active, static_cast<int>(active.size()));
    if (!BuildBatch()) return;
    const int ret = llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get());
    if (ret != 0)
      throw std::runtime_error("Could not decode llama batch (llama_process returned " +
                               std::to_string(ret) + ")");
    Sample();
  }

  void Run() {
    WorkerMarker marker(this);
    for (;;) {
      {
        std::unique_lock<std::mutex> lock(mu);
        cv.wait(lock, [this] { return stopping || !admitted.empty() || !active.empty(); });
        if (stopping) return;
      }
      try {
        Step();
      } catch (const std::exception& error) {
        // Memory state after a failed decode is unknown, so every active
        // sequence fails; queued requests are untouched and admitted next.
        FinishWhere(Status::Internal, error.what(), [](const Sequence&) { return true; });
      }
    }
  }

  void Stop() {
    if (CompletingScheduler(this) || running_worker == this)
      throw std::logic_error("Cannot stop or destroy a scheduler from its callback");
    std::call_once(stop_once, [this] {
      {
        std::lock_guard<std::mutex> lock(mu);
        stopping = true;
      }
      cv.notify_all();
      if (worker.joinable()) worker.join();
      // Swaps never allocate, so no request can be lost between its container and here.
      std::vector<std::unique_ptr<Request>> pending_admitted;
      {
        std::lock_guard<std::mutex> lock(mu);
        pending_admitted.swap(admitted);
        shutdown_queue.swap(queue);
        queued_bytes = 0;
      }
      if (ctx) {
        FinishWhere(Status::Unavailable, "The model is unloading",
                    [](const Sequence&) { return true; });
      }
      auto drain = [this](std::unique_ptr<Request>& request) {
        {
          std::lock_guard<std::mutex> lock(mu);
          if (request->seq_id >= 0) {
            free_seq_ids.push_back(request->seq_id);
            reserved_tokens -= request->reserved;
            --claimed;
          }
          ++completed;
        }
        CompleteRequest(request->callbacks,
                        FallbackFailure(Status::Unavailable, "The model is unloading"));
        request.reset();
      };
      for (auto& request : pending_admitted) drain(request);
      for (auto& request : shutdown_queue) drain(request);
      shutdown_queue.clear();
    });
  }
};

Scheduler::Scheduler(llama_model* model, const SchedulerConfig& config)
    : impl_(std::make_unique<Impl>(model, config)) {}

Scheduler::~Scheduler() = default;

void Scheduler::Submit(const std::string& prompt, std::optional<int> max_tokens,
                       float temperature,
                       GenerationCallbacks callbacks) {
  impl_->Submit(prompt, max_tokens, temperature, std::move(callbacks));
}

void Scheduler::Stop() { impl_->Stop(); }

SchedulerStats Scheduler::Stats() const {
  std::lock_guard<std::mutex> lock(impl_->mu);
  SchedulerStats stats;
  stats.active = impl_->claimed;
  stats.queued = static_cast<int>(impl_->queue.size());
  stats.reserved_tokens = impl_->reserved_tokens;
  stats.peak_active = impl_->peak_claimed;
  stats.completed = impl_->completed;
  stats.stopping = impl_->stopping;
  return stats;
}

const SchedulerConfig& Scheduler::config() const { return impl_->config; }

int Scheduler::context_tokens() const { return impl_->context; }

}  // namespace kinfer::libllama
