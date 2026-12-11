// CPU tests for the libllama continuous-batching scheduler.
#include <llama.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <future>
#include <memory>
#include <mutex>
#include <new>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "scheduler.h"

using namespace kinfer::libllama;
using namespace std::chrono_literals;

// Fail one worker allocation without affecting the test/controller thread.
thread_local bool fail_next_allocation = false;
void* operator new(std::size_t size) {
  if (std::exchange(fail_next_allocation, false)) throw std::bad_alloc();
  if (void* memory = std::malloc(size ? size : 1)) return memory;
  throw std::bad_alloc();
}
void operator delete(void* memory) noexcept { std::free(memory); }
void operator delete(void* memory, std::size_t) noexcept { std::free(memory); }

namespace {
int failures = 0;

#define CHECK(cond, ...)                                     \
  do {                                                       \
    if (!(cond)) {                                           \
      ++failures;                                            \
      std::printf("  FAIL %s:%d: %s ", __FILE__, __LINE__, #cond); \
      std::printf(__VA_ARGS__);                              \
      std::printf("\n");                                     \
    }                                                        \
  } while (0)

struct Call {
  std::promise<GenerationOutcome> promise;
  std::shared_future<GenerationOutcome> future = promise.get_future().share();
  std::atomic<int> completions{0};
  std::atomic<int> tokens{0};
  std::atomic<bool> cancel{false};
  std::mutex mu;
  std::string streamed;

  const GenerationOutcome& Wait(std::chrono::seconds timeout = 300s) {
    if (future.wait_for(timeout) != std::future_status::ready) {
      std::printf("  FAIL request did not complete within %llds\n",
                  static_cast<long long>(timeout.count()));
      std::fflush(stdout);
      std::abort();
    }
    return future.get();
  }
  bool Ready() const { return future.wait_for(0s) == std::future_status::ready; }
};

std::shared_ptr<Call> Submit(Scheduler& s, const std::string& prompt,
                             std::optional<int> limit,
                             std::function<void()> poll = {}, std::function<void()> completed = {}) {
  auto call = std::make_shared<Call>();
  GenerationCallbacks cb;
  cb.cancelled = [call, poll] {
    if (poll) poll();
    return call->cancel.load();
  };
  cb.on_token = [call](std::string_view piece) {
    std::lock_guard<std::mutex> lock(call->mu);
    call->streamed.append(piece);
    ++call->tokens;
  };
  cb.on_complete = [call, completed](GenerationOutcome&& outcome) {
    if (completed) completed();
    if (call->completions.fetch_add(1) == 0) call->promise.set_value(std::move(outcome));
  };
  s.Submit(prompt, limit, 0.0f, std::move(cb));
  return call;
}

struct WorkerBarrier {
  std::promise<void> entered;
  std::future<void> ready = entered.get_future();
  std::promise<void> release;
  std::shared_future<void> resume = release.get_future().share();
  std::atomic<bool> used{false};

  void Poll() {
    if (!used.exchange(true)) {
      entered.set_value();
      if (resume.wait_for(30s) != std::future_status::ready) std::abort();
    }
  }
  void Wait() {
    if (ready.wait_for(30s) != std::future_status::ready) std::abort();
  }
};

void WaitForTokens(Call& call, int n) {
  for (int i = 0; i < 6000 && call.tokens.load() < n && !call.Ready(); ++i)
    std::this_thread::sleep_for(10ms);
}

std::string Chat(const std::string& user) {
  return "<|im_start|>user\n" + user + "<|im_end|>\n<|im_start|>assistant\n";
}

std::string Lower(std::string s) {
  std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) { return std::tolower(c); });
  return s;
}

// Words a small chat model recalls reliably when run alone.
const std::vector<std::string> kWords = {"pineapple", "volcano", "banana", "glacier",
                                         "tiger",     "cactus",  "rocket", "penguin"};

std::string SecretPrompt(size_t i, int padding) {
  std::string filler;
  for (int p = 0; p < padding; ++p)
    filler += "This sentence is background text that you should ignore. ";
  return Chat(filler + "The secret word is " + kWords[i] +
              ". What is the secret word? Answer with only the secret word.");
}

const std::string kLongPrompt =
    Chat("Count from 1 to 500 in digits, separated by commas. Do not stop early.");

SchedulerConfig Config(int active, int queued = 32, int seq_tokens = 4096, int context = 0,
                       int batch = 512) {
  SchedulerConfig c;
  c.max_active_sequences = active;
  c.max_queued_requests = queued;
  c.max_sequence_tokens = seq_tokens;
  c.context_tokens = context;
  c.batch_tokens = batch;
  return c;
}

void ExpectIdle(Scheduler& s) {
  for (int i = 0; i < 200 && s.Stats().active != 0; ++i) std::this_thread::sleep_for(10ms);
  auto st = s.Stats();
  CHECK(st.active == 0 && st.queued == 0 && st.reserved_tokens == 0,
        "active=%d queued=%d reserved=%d", st.active, st.queued, st.reserved_tokens);
}

void ExpectOnce(const std::vector<std::shared_ptr<Call>>& calls) {
  std::this_thread::sleep_for(50ms);
  for (auto& c : calls) CHECK(c->completions.load() == 1, "completions=%d", c->completions.load());
}

void TestConfigValidation(llama_model* model) {
  std::puts("config validation");
  CHECK(SchedulerConfig{}.max_active_sequences == 8, "default active sequences");
  CHECK(SchedulerConfig{}.ResolvedContextTokens() == 32768, "default shared pool");
  auto rejects = [&](SchedulerConfig c, const char* what) {
    bool threw = false;
    try {
      Scheduler s(model, c);
    } catch (const std::invalid_argument& e) {
      threw = true;
      std::printf("  rejected (%s): %s\n", what, e.what());
    }
    CHECK(threw, "%s", what);
  };
  rejects(Config(0), "zero active sequences");
  rejects(Config(4, 32, 4096, 2048), "context below sequence maximum");
  rejects(Config(8, 32, 4096, 0, 4), "batch smaller than active sequences");
  rejects(Config(1, -1), "negative queue");
  rejects(Config(1, 32, 0), "zero sequence maximum");
  rejects(Config(1, 32, -1), "negative sequence maximum");
  {
    Scheduler small(model, Config(2, 32, 256));
    auto reply = Submit(small, SecretPrompt(0, 0), 16);
    CHECK(reply->Wait().status == Status::Ok, "smaller sequence capacity works");
    auto too_large = Submit(small, Chat("Hello"), 256);
    CHECK(too_large->Wait().status == Status::InvalidArgument, "small context rejects oversized reservation");
  }
  Scheduler ok(model, Config(4));
  CHECK(ok.context_tokens() == 4 * 4096, "default pool=%d", ok.context_tokens());
}

void TestInvalidArguments(Scheduler& s) {
  std::puts("invalid arguments");
  auto zero = Submit(s, Chat("Hello"), 0);
  CHECK(zero->Ready(), "rejected synchronously");
  CHECK(zero->Wait().status == Status::InvalidArgument &&
            zero->Wait().message.find("positive MAX_TOKENS") != std::string::npos,
        "%s", zero->Wait().message.c_str());
  auto full = Submit(s, Chat("Hello"), s.config().max_sequence_tokens);
  CHECK(full->Wait().status == Status::InvalidArgument &&
            full->Wait().message.find("exceed context") != std::string::npos,
        "%s", full->Wait().message.c_str());
  ExpectOnce({zero, full});
}

void TestImplicitOutputBudget(llama_model* model) {
  std::puts("omitted limit reserves the remaining sequence");
  Scheduler s(model, Config(1, 32, 256, 0, 128));
  auto implicit = Submit(s, kLongPrompt, std::nullopt);
  const auto& result = implicit->Wait();
  CHECK(result.status == Status::Ok, "%s", result.message.c_str());
  if (result.status != Status::Ok) return;
  const auto& m = result.metrics;
  const int budget = s.config().max_sequence_tokens - m.prompt_tokens;
  CHECK(m.reserved_tokens == s.config().max_sequence_tokens,
        "reserved=%d", m.reserved_tokens);
  CHECK(m.generated_tokens > 0 && m.generated_tokens <= budget,
        "generated=%d budget=%d", m.generated_tokens, budget);
  auto explicit_limit = Submit(s, kLongPrompt, budget);
  const auto& explicit_result = explicit_limit->Wait();
  CHECK(explicit_result.status == Status::Ok &&
            explicit_result.metrics.generated_tokens == m.generated_tokens,
        "an explicit limit equal to the automatic budget produces the same token count");
  Scheduler full(model, Config(1, 32, m.prompt_tokens, 0, m.prompt_tokens));
  auto no_room = Submit(full, kLongPrompt, std::nullopt);
  CHECK(no_room->Wait().status == Status::InvalidArgument,
        "a prompt filling the sequence leaves no room to generate");
  ExpectOnce({implicit, explicit_limit, no_room});
  ExpectIdle(s);
}

std::vector<std::string> RunSecrets(Scheduler& s, bool all_at_once, int* peak) {
  std::vector<std::shared_ptr<Call>> calls;
  std::vector<std::string> replies;
  const int paddings[] = {0, 40, 0, 120, 5, 0, 200, 15};
  for (size_t i = 0; i < kWords.size(); ++i) {
    calls.push_back(Submit(s, SecretPrompt(i, paddings[i]), 16));
    if (!all_at_once) calls.back()->Wait();
  }
  *peak = 0;
  for (auto& c : calls) {
    const auto& o = c->Wait();
    CHECK(o.status == Status::Ok, "%s", o.message.c_str());
    CHECK(o.reply == c->streamed, "streamed tokens must equal the reply");
    *peak = std::max(*peak, o.metrics.peak_active_sequences);
    replies.push_back(o.reply);
  }
  ExpectOnce(calls);
  return replies;
}

void TestIsolation(llama_model* model) {
  std::puts("sequence isolation and mixed prompt lengths");
  std::vector<std::string> baseline, batched;
  int peak = 0;
  {
    Scheduler sequential(model, Config(1));
    baseline = RunSecrets(sequential, false, &peak);
  }
  {
    Scheduler concurrent(model, Config(4));
    batched = RunSecrets(concurrent, true, &peak);
    CHECK(peak >= 2 && peak <= 4, "peak active=%d", peak);
    std::printf("  peak active sequences: %d\n", peak);
    ExpectIdle(concurrent);
  }
  for (size_t i = 0; i < kWords.size(); ++i) {
    CHECK(Lower(baseline[i]).find(kWords[i]) != std::string::npos, "sequential baseline for %s answered '%s'",
          kWords[i].c_str(), baseline[i].c_str());
    const auto reply = Lower(batched[i]);
    CHECK(reply.find(kWords[i]) != std::string::npos, "seq %zu answered '%s'", i, batched[i].c_str());
    for (size_t j = 0; j < kWords.size(); ++j)
      if (j != i)
        CHECK(reply.find(kWords[j]) == std::string::npos, "seq %zu contaminated with '%s': '%s'", i,
              kWords[j].c_str(), batched[i].c_str());
    if (batched[i] != baseline[i])
      std::printf("  text differs from sequential for %s: '%s' vs '%s'\n", kWords[i].c_str(),
                  batched[i].c_str(), baseline[i].c_str());
  }
}

void TestNearLimitPrompt(llama_model* model) {
  std::puts("near-limit prompt alongside short ones");
  Scheduler s(model, Config(4));
  auto big = Submit(s, SecretPrompt(1, 330), 24);
  auto small = Submit(s, SecretPrompt(2, 0), 16);
  const auto& b = big->Wait();
  CHECK(b.status == Status::Ok, "%s", b.message.c_str());
  std::printf("  long prompt tokens=%d reserved=%d reply='%s'\n", b.metrics.prompt_tokens,
              b.metrics.reserved_tokens, b.reply.c_str());
  CHECK(b.metrics.prompt_tokens > 3000 && b.metrics.reserved_tokens <= 4096, "prompt=%d",
        b.metrics.prompt_tokens);
  CHECK(Lower(b.reply).find(kWords[1]) != std::string::npos, "long recall '%s'", b.reply.c_str());
  CHECK(Lower(small->Wait().reply).find(kWords[2]) != std::string::npos, "short recall '%s'",
        small->Wait().reply.c_str());
  ExpectIdle(s);
}

void TestSlotReuseAndLateJoin(llama_model* model) {
  std::puts("slot reuse and late join");
  Scheduler s(model, Config(2));
  std::vector<std::shared_ptr<Call>> calls;
  for (int i = 0; i < 8; ++i) calls.push_back(Submit(s, SecretPrompt(i % kWords.size(), i), 12));
  int peak = 0;
  for (auto& c : calls) {
    CHECK(c->Wait().status == Status::Ok, "%s", c->Wait().message.c_str());
    peak = std::max(peak, c->Wait().metrics.peak_active_sequences);
  }
  CHECK(peak == 2, "peak=%d", peak);
  CHECK(s.Stats().peak_active <= 2, "stats peak=%d", s.Stats().peak_active);
  ExpectOnce(calls);
  ExpectIdle(s);

  // Hold the worker with the first request active so the late one is admitted beside it.
  WorkerBarrier barrier;
  auto first = Submit(s, kLongPrompt, 200, [&] { barrier.Poll(); });
  barrier.Wait();
  CHECK(!first->Ready(), "long request still active");
  auto late = Submit(s, SecretPrompt(3, 0), 12);
  barrier.release.set_value();
  const auto& l = late->Wait();
  CHECK(l.status == Status::Ok && l.metrics.peak_active_sequences == 2,
        "late request joined: peak=%d", l.metrics.peak_active_sequences);
  CHECK(l.metrics.queue_ms < 100, "late request admitted promptly: %.1fms", l.metrics.queue_ms);
  first->cancel = true;
  const auto& f = first->Wait();
  CHECK(f.metrics.peak_active_sequences == 2, "first request shared a batch: peak=%d",
        f.metrics.peak_active_sequences);
  CHECK(f.metrics.admission_at_ms < l.metrics.admission_at_ms &&
            f.metrics.first_token_at_ms > 0 && l.metrics.first_token_at_ms > 0,
        "both sequences were admitted and sampled");
  ExpectIdle(s);
}

void TestFifoTokenBudget(llama_model* model) {
  std::puts("FIFO token-budget admission");
  // 4096 shared tokens: A (~3625) leaves room for C (~80) but not B (~1030).
  Scheduler s(model, Config(3, 32, 4096, 4096, 128));
  auto a = Submit(s, kLongPrompt, 3600);
  WaitForTokens(*a, 5);
  CHECK(!a->Ready(), "A still active");
  auto b = Submit(s, SecretPrompt(0, 0), 1000);
  auto st = s.Stats();
  CHECK(st.queued == 1 && st.active == 1, "B waits for tokens: active=%d queued=%d", st.active, st.queued);
  auto c = Submit(s, SecretPrompt(1, 0), 50);
  st = s.Stats();
  CHECK(st.queued == 2 && st.active == 1, "C does not pass B: active=%d queued=%d", st.active, st.queued);
  a->cancel = true;
  CHECK(a->Wait().status == Status::Cancelled, "A cancelled");
  const auto& bo = b->Wait();
  const auto& co = c->Wait();
  CHECK(bo.status == Status::Ok && co.status == Status::Ok, "%s / %s", bo.message.c_str(), co.message.c_str());
  CHECK(co.metrics.admission_order > bo.metrics.admission_order, "admission order B=%llu C=%llu",
        static_cast<unsigned long long>(bo.metrics.admission_order),
        static_cast<unsigned long long>(co.metrics.admission_order));
  CHECK(co.metrics.admission_at_ms >= bo.metrics.admission_at_ms, "shared-clock FIFO admission");
  for (const auto* m : {&bo.metrics, &co.metrics}) {
    CHECK(std::abs(m->ttft_ms - m->queue_ms - m->decode_ttft_ms) < 0.001,
          "TTFT includes queue: %.3f = %.3f + %.3f", m->ttft_ms, m->queue_ms, m->decode_ttft_ms);
    CHECK(m->enqueue_at_ms <= m->admission_at_ms &&
              m->admission_at_ms <= m->first_token_at_ms &&
              m->first_token_at_ms <= m->completion_at_ms,
          "native timestamp order");
  }
  ExpectOnce({a, b, c});
  ExpectIdle(s);
}

void TestOverflow(llama_model* model) {
  std::puts("queue overflow");
  Scheduler s(model, Config(1, 2));
  auto a = Submit(s, kLongPrompt, 300);
  WaitForTokens(*a, 2);
  auto b = Submit(s, SecretPrompt(0, 0), 8);
  auto c = Submit(s, SecretPrompt(1, 0), 8);
  auto d = Submit(s, SecretPrompt(2, 0), 8);
  CHECK(d->Ready() && d->Wait().status == Status::Unavailable, "overflow rejected immediately: %s",
        d->Ready() ? d->Wait().message.c_str() : "pending");
  std::printf("  overflow message: %s\n", d->Wait().message.c_str());
  a->cancel = true;
  CHECK(b->Wait().status == Status::Ok && c->Wait().status == Status::Ok, "queued requests still served");
  ExpectOnce({a, b, c, d});
  ExpectIdle(s);
}

void TestCancellation(llama_model* model) {
  std::puts("cancellation");
  Scheduler s(model, Config(1));
  auto a = Submit(s, kLongPrompt, 300);
  WaitForTokens(*a, 3);
  auto b = Submit(s, SecretPrompt(0, 0), 8);
  b->cancel = true;
  CHECK(b->Wait(30s).status == Status::Cancelled, "queued request cancelled");
  CHECK(!a->Ready(), "active request unaffected");
  a->cancel = true;
  const auto& ao = a->Wait(30s);
  CHECK(ao.status == Status::Cancelled && ao.metrics.generated_tokens > 0, "active cancelled after %d tokens",
        ao.metrics.generated_tokens);
  auto c = Submit(s, SecretPrompt(4, 0), 12);
  CHECK(c->Wait().status == Status::Ok && Lower(c->Wait().reply).find(kWords[4]) != std::string::npos,
        "capacity reused after cancellation: '%s'", c->Wait().reply.c_str());
  ExpectOnce({a, b, c});
  ExpectIdle(s);
}

void TestShutdown(llama_model* model) {
  std::puts("shutdown with active and queued work");
  auto s = std::make_unique<Scheduler>(model, Config(2));
  WorkerBarrier barrier;
  std::vector<std::shared_ptr<Call>> calls;
  calls.push_back(Submit(*s, kLongPrompt, 300, [&] { barrier.Poll(); }));
  barrier.Wait();
  for (int i = 1; i < 5; ++i) calls.push_back(Submit(*s, kLongPrompt, 300));
  auto stopped = std::async(std::launch::async, [&] { s->Stop(); });
  const auto deadline = std::chrono::steady_clock::now() + 5s;
  while (!s->Stats().stopping && std::chrono::steady_clock::now() < deadline)
    std::this_thread::yield();
  CHECK(s->Stats().stopping, "Stop established the shutdown boundary");
  for (auto& c : calls) CHECK(!c->Ready(), "request outstanding at shutdown");
  barrier.release.set_value();
  if (stopped.wait_for(30s) != std::future_status::ready) std::abort();
  stopped.get();
  for (auto& c : calls) CHECK(c->Wait(30s).status == Status::Unavailable, "%s", c->Wait().message.c_str());
  auto after = Submit(*s, Chat("Hello"), 4);
  CHECK(after->Ready() && after->Wait().status == Status::Unavailable, "submit after stop rejected");
  calls.push_back(after);
  s.reset();
  ExpectOnce(calls);
}

void TestActivationAllocationFailure(llama_model* model) {
  std::puts("activation allocation failure retains requests and capacity");
  Scheduler s(model, Config(3));
  WorkerBarrier barrier;
  auto first = Submit(s, kLongPrompt, 300, [&] { barrier.Poll(); });
  barrier.Wait();
  auto second = Submit(s, kLongPrompt, 300);
  auto third = Submit(s, kLongPrompt, 300);
  std::atomic<bool> injected{false};
  auto queued = Submit(s, SecretPrompt(0, 0), 12, [&] {
    if (!injected.exchange(true)) fail_next_allocation = true;
  });
  barrier.release.set_value();
  for (auto& c : {first, second, third})
    CHECK(c->Wait(30s).status == Status::Internal, "admitted request completed after allocation failure");
  CHECK(injected, "allocation failure injected on the worker");
  CHECK(queued->Wait(30s).status == Status::Ok, "queued request still served");
  auto reuse = Submit(s, SecretPrompt(1, 0), 12);
  CHECK(reuse->Wait(30s).status == Status::Ok, "capacity reusable after allocation failure");
  ExpectOnce({first, second, third, queued, reuse});
  ExpectIdle(s);
}

void TestCancellationAllocationFailure(llama_model* model) {
  std::puts("queued cancellation completion survives allocation failure");
  Scheduler s(model, Config(3));
  WorkerBarrier barrier;
  auto active = Submit(s, kLongPrompt, 300, [&] { barrier.Poll(); });
  barrier.Wait();
  auto admitted_first = Submit(s, SecretPrompt(1, 0), 12);
  auto admitted_second = Submit(s, SecretPrompt(2, 0), 12);
  auto first = Submit(s, Chat("Hello"), 8);
  std::atomic<bool> injected{false};
  std::atomic<bool> reached_completion{false};
  auto second = Submit(s, Chat("Hello"), 8, [&] {
    if (!injected.exchange(true)) fail_next_allocation = true;
  }, [&] {
    reached_completion = true;
    // A short diagnostic may use SSO. Do not let the armed failure hit the next step.
    fail_next_allocation = false;
  });
  first->cancel = true;
  second->cancel = true;
  barrier.release.set_value();
  for (auto& call : {first, second})
    CHECK(call->Wait(30s).status == Status::Cancelled, "queued cancellation completed");
  CHECK(injected && reached_completion, "completion reached with an allocation failure armed");
  for (auto& call : {admitted_first, admitted_second})
    CHECK(call->Wait(30s).status == Status::Ok, "fresh admitted request remains owned");
  active->cancel = true;
  CHECK(active->Wait(30s).status == Status::Cancelled, "active request remains owned");
  auto reuse = Submit(s, SecretPrompt(0, 0), 12);
  CHECK(reuse->Wait(30s).status == Status::Ok, "capacity reusable");
  ExpectOnce({active, admitted_first, admitted_second, first, second, reuse});
  ExpectIdle(s);
}

void TestShutdownAllocationFailure(llama_model* model) {
  std::puts("shutdown drain survives allocation failure");
  Scheduler s(model, Config(2));
  WorkerBarrier barrier;
  std::vector<std::shared_ptr<Call>> calls;
  calls.push_back(Submit(s, kLongPrompt, 300, [&] { barrier.Poll(); }));
  barrier.Wait();
  for (int i = 0; i < 4; ++i) calls.push_back(Submit(s, kLongPrompt, 300));
  auto stopped = std::async(std::launch::async, [&] {
    fail_next_allocation = true;
    s.Stop();
    fail_next_allocation = false;
    // A different thread may reuse the departed worker's ID.
    s.Stop();
  });
  const auto deadline = std::chrono::steady_clock::now() + 5s;
  while (!s.Stats().stopping && std::chrono::steady_clock::now() < deadline)
    std::this_thread::yield();
  CHECK(s.Stats().stopping, "shutdown boundary established");
  barrier.release.set_value();
  if (stopped.wait_for(30s) != std::future_status::ready) std::abort();
  stopped.get();
  std::thread later([&] { s.Stop(); });
  later.join();
  for (auto& call : calls)
    CHECK(call->Wait(30s).status == Status::Unavailable, "shutdown request completed");
  s.Stop();
  ExpectOnce(calls);
  ExpectIdle(s);
}

void TestCallbackStopReentry(llama_model* model) {
  std::puts("callback Stop reentry is rejected without joining");
  Scheduler s(model, Config(1));
  auto call = std::make_shared<Call>();
  GenerationCallbacks cb;
  cb.on_complete = [&, call](GenerationOutcome&& outcome) {
    bool rejected = false;
    try { s.Stop(); } catch (const std::logic_error&) { rejected = true; }
    CHECK(rejected, "callback Stop rejected");
    ++call->completions;
    call->promise.set_value(std::move(outcome));
  };
  s.Submit(Chat("Hello"), 1, 0, cb);
  CHECK(call->Wait(30s).status == Status::Ok, "worker callback returns normally");
  // A Stop-owned pending completion also runs inside the completion guard.
  WorkerBarrier barrier;
  auto active = Submit(s, kLongPrompt, 300, [&] { barrier.Poll(); });
  barrier.Wait();
  auto pending = std::make_shared<Call>();
  Scheduler nested(model, Config(1));
  cb.on_complete = [&, pending](GenerationOutcome&& outcome) {
    bool rejected = false;
    try { s.Stop(); } catch (const std::logic_error&) { rejected = true; }
    CHECK(rejected, "Stop-owned callback reentry rejected");
    GenerationCallbacks inner;
    inner.on_complete = [&](GenerationOutcome&&) {
      bool nested_rejected = false;
      try { s.Stop(); } catch (const std::logic_error&) { nested_rejected = true; }
      CHECK(nested_rejected, "nested callback cannot reenter outer Stop");
    };
    nested.Submit(Chat("Hello"), 0, 0, std::move(inner));
    ++pending->completions;
    pending->promise.set_value(std::move(outcome));
  };
  s.Submit(Chat("Hello"), 1, 0, cb);
  auto stopped = std::async(std::launch::async, [&] { s.Stop(); });
  const auto deadline = std::chrono::steady_clock::now() + 5s;
  while (!s.Stats().stopping && std::chrono::steady_clock::now() < deadline) std::this_thread::yield();
  CHECK(s.Stats().stopping, "external Stop owns shutdown while worker is in a callback");
  barrier.release.set_value();
  if (stopped.wait_for(30s) != std::future_status::ready) std::abort();
  stopped.get();
  CHECK(pending->Wait(30s).status == Status::Unavailable, "pending completion from Stop");
  ExpectOnce({call, active, pending});
}
}  // namespace

int main(int argc, char** argv) {
  if (argc != 2) {
    std::fprintf(stderr, "usage: %s MODEL.gguf\n", argv[0]);
    return 2;
  }
  llama_log_set([](ggml_log_level level, const char* text, void*) {
    if (level >= GGML_LOG_LEVEL_WARN) std::fputs(text, stderr);
  }, nullptr);
  llama_backend_init();
  auto params = llama_model_default_params();
  params.n_gpu_layers = 0;
  llama_model* model = llama_model_load_from_file(argv[1], params);
  if (!model) {
    std::fprintf(stderr, "could not load %s\n", argv[1]);
    return 2;
  }
  const auto start = std::chrono::steady_clock::now();
  TestConfigValidation(model);
  {
    Scheduler s(model, Config(4));
    TestInvalidArguments(s);
  }
  TestImplicitOutputBudget(model);
  TestIsolation(model);
  TestNearLimitPrompt(model);
  TestSlotReuseAndLateJoin(model);
  TestFifoTokenBudget(model);
  TestOverflow(model);
  TestCancellation(model);
  TestShutdown(model);
  TestActivationAllocationFailure(model);
  TestCancellationAllocationFailure(model);
  TestShutdownAllocationFailure(model);
  TestCallbackStopReentry(model);
  llama_model_free(model);
  llama_backend_free();
  std::printf("%s (%d failures, %.1fs)\n", failures ? "FAILED" : "PASSED", failures,
              std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count());
  return failures ? 1 : 0;
}
