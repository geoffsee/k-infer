#pragma once

#include <llama.h>

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <string_view>

namespace kinfer::libllama {

struct SchedulerConfig {
  int max_active_sequences = 8;
  int max_queued_requests = 32;
  size_t max_queued_bytes = size_t{64} << 20;
  int max_sequence_tokens = 4096;
  // Shared KV budget across all active sequences; 0 means
  // max_sequence_tokens * max_active_sequences.
  int context_tokens = 0;
  int batch_tokens = 512;

  int ResolvedContextTokens() const;
  // Empty when the configuration is usable.
  std::string Validate() const;
};

enum class Status { Ok, InvalidArgument, Unavailable, Cancelled, Internal };

struct GenerationMetrics {
  int prompt_tokens = 0;
  int generated_tokens = 0;
  int decode_steps = 0;
  int reserved_tokens = 0;
  int peak_active_sequences = 0;
  uint64_t admission_order = 0;
  double queue_ms = 0;    // enqueue -> admission
  double ttft_ms = 0;     // enqueue -> first sampled token
  double decode_ttft_ms = 0;  // admission -> first sampled token
  // Native steady-clock timestamps, comparable only within this process.
  double enqueue_at_ms = 0;
  double admission_at_ms = 0;
  double first_token_at_ms = 0;
  double completion_at_ms = 0;
  double prefill_ms = 0;  // first prompt batch -> first sampled token
  double decode_ms = 0;   // first sampled token -> finish
  double total_ms = 0;    // enqueue -> finish
};

struct GenerationOutcome {
  Status status = Status::Ok;
  std::string message;
  std::string reply;
  GenerationMetrics metrics;
};

struct GenerationCallbacks {
  // Polled on the scheduler thread while the request is queued or active.
  // Must not call Scheduler members: queued predicates run under its mutex.
  std::function<bool()> cancelled;
  // Every sampled token that becomes part of the reply passes through here, in
  // order, on the scheduler thread.
  std::function<void(std::string_view)> on_token;
  // Called exactly once. Requests rejected at submission complete on the
  // submitting thread; normal completions run on the worker, and Stop() runs
  // pending completions on its calling thread. Completion callbacks must not throw.
  std::function<void(GenerationOutcome&&)> on_complete;
};

struct SchedulerStats {
  int active = 0;  // admitted, including those not yet picked up by the worker
  int queued = 0;
  int reserved_tokens = 0;
  int peak_active = 0;
  uint64_t completed = 0;
  bool stopping = false;
};

// Continuous-batching generation over one llama context. A single worker
// thread owns the context; every request gets its own sequence ID, sampler,
// and positions. Admission is FIFO and needs both a free sequence slot and
// enough unreserved tokens (prompt plus generation budget) in the shared KV budget.
class Scheduler {
 public:
  // The model is borrowed and must outlive the scheduler.
  Scheduler(llama_model* model, const SchedulerConfig& config);
  ~Scheduler();
  Scheduler(const Scheduler&) = delete;
  Scheduler& operator=(const Scheduler&) = delete;

  // An omitted limit allows generation up to the end of the sequence context.
  void Submit(const std::string& prompt, std::optional<int> max_tokens,
              float temperature,
              GenerationCallbacks callbacks);
  // Stops the worker after its current step and fails outstanding work with
  // Status::Unavailable. Idempotent.
  // Calling Stop() from this scheduler's callbacks throws std::logic_error before
  // waiting or joining. Destroying the scheduler from a callback is forbidden and
  // terminates the process rather than deadlocking or accessing a freed context.
  void Stop();

  SchedulerStats Stats() const;
  const SchedulerConfig& config() const;
  int context_tokens() const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

const char* StatusName(Status status);

}  // namespace kinfer::libllama
