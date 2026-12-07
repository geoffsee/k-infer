import java.lang.reflect.Field;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Locale;
import java.util.Random;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;
import java.util.concurrent.TimeUnit;
import kotlin.coroutines.EmptyCoroutineContext;
import kotlinx.coroutines.BuildersKt;
import kotlinx.coroutines.Job;
import kotlinx.coroutines.JobKt;
import kotlinx.coroutines.TimeoutKt;
import org.gsio.kkt.runtime.ChatInput;
import org.gsio.kkt.runtime.ChatTextKt;
import org.gsio.kkt.runtime.TritonGenerationResult;
import org.gsio.kkt.runtime.TritonMetalService;

/**
 * Real JVM/JNI GPU checks. REPO REQUESTS short|long MAX_TOKENS [sweep|late|soak] [RESULT_DIR] [BASELINE_DIR].
 * Saves complete prompts, replies, and native metrics. Baselines must use identical prompts and limits.
 */
public final class LibLlamaConcurrencyBench {
    private static final String[] WORDS = {"pineapple", "volcano", "banana", "glacier", "tiger", "cactus",
            "rocket", "penguin", "lantern", "walrus", "saxophone", "meadow", "comet", "anchor", "orchid", "kettle"};
    private static final int[] LATE_LIMITS = {512, 256, 16, 64, 32, 128, 512, 16, 256, 64, 32, 128};

    private static String prompt(int index, boolean longPrompt) {
        // 3896 prompt tokens on the pinned LFM3 tokenizer, leaving room for MAX_TOKENS=128.
        String filler = longPrompt ? "This sentence is background text that you should ignore. ".repeat(385) : "";
        String user = filler + "The secret word is " + WORDS[index % WORDS.length]
                + ". First write the secret word, then list the integers from 1 to 200 separated by commas.";
        return ChatTextKt.buildChatMlPrompt(new ChatInput("You are a helpful assistant.", List.of(), user, 128, 0f))
                + "<think></think>";
    }

    private static TritonGenerationResult run(TritonMetalService service, String prompt, int limit,
                                              Job job, long timeoutMs) throws Exception {
        return BuildersKt.runBlocking(job == null ? EmptyCoroutineContext.INSTANCE : job,
                (scope, continuation) -> timeoutMs > 0
                        ? TimeoutKt.withTimeout(timeoutMs,
                            (inner, next) -> service.generateWithMetrics(prompt, limit, 0f, true, next), continuation)
                        : service.generateWithMetrics(prompt, limit, 0f, true, continuation));
    }

    private static long kb(Path path, String key) throws Exception {
        for (String line : Files.readAllLines(path))
            if (line.startsWith(key + ":")) return Long.parseLong(line.replaceAll("\\D", ""));
        return -1;
    }

    private static String memory() throws Exception {
        return String.format(Locale.ROOT, "rssMiB=%.1f hwmMiB=%.1f hostAvailableMiB=%.1f",
                kb(Path.of("/proc/self/status"), "VmRSS") / 1024.0,
                kb(Path.of("/proc/self/status"), "VmHWM") / 1024.0,
                kb(Path.of("/proc/meminfo"), "MemAvailable") / 1024.0);
    }

    private static double number(String json, String key) {
        int at = json.indexOf("\"" + key + "\":");
        if (at < 0) throw new IllegalStateException("Missing metric " + key);
        int start = at + key.length() + 3, end = start;
        while (end < json.length() && "-0123456789.eE+".indexOf(json.charAt(end)) >= 0) end++;
        return Double.parseDouble(json.substring(start, end));
    }

    private static String stats(List<Double> values) {
        if (values.isEmpty()) return "no samples";
        var sorted = new ArrayList<>(values);
        sorted.sort(null);
        return String.format(Locale.ROOT, "min=%.1f p50=%.1f p95=%.1f mean=%.1f max=%.1f", sorted.get(0),
                sorted.get(sorted.size() / 2), sorted.get(Math.min(sorted.size() - 1, (int) (sorted.size() * .95))),
                sorted.stream().mapToDouble(Double::doubleValue).average().orElseThrow(), sorted.get(sorted.size() - 1));
    }

    // Diagnostic access only, without changing the published service API.
    private static Object dispatcher(TritonMetalService service) throws Exception {
        Field field = TritonMetalService.class.getDeclaredField("dispatcher");
        field.setAccessible(true);
        return field.get(service);
    }

    private static Object diagnostic(Object dispatcher, String name) throws Exception {
        var method = dispatcher.getClass().getMethod(name);
        method.setAccessible(true);
        return method.invoke(dispatcher);
    }

    static void awaitWarmupDrain(Object dispatch, long timeoutMillis) throws Exception {
        long deadline = System.nanoTime() + TimeUnit.MILLISECONDS.toNanos(timeoutMillis);
        while ((int) diagnostic(dispatch, "getPendingRequests") != 0 && System.nanoTime() < deadline) Thread.sleep(10);
        if ((int) diagnostic(dispatch, "getPendingRequests") != 0)
            throw new IllegalStateException("Warmup callbacks did not drain within " + timeoutMillis + " ms");
    }

    static boolean expectedTimeout(String mode, int index, Exception error) {
        if (!mode.equals("soak") || index % 79 != 0 || !(error instanceof java.util.concurrent.ExecutionException))
            return false;
        Throwable cause = error.getCause();
        return cause instanceof kotlinx.coroutines.TimeoutCancellationException
                || cause instanceof java.util.concurrent.TimeoutException;
    }

    public static void main(String[] args) throws Exception {
        int requests = Integer.parseInt(args[1]), limit = Integer.parseInt(args[3]);
        boolean longPrompt = args[2].equals("long");
        String mode = args.length > 4 ? args[4] : "sweep";
        Path output = Path.of(args.length > 5 ? args[5] : "bench-results");
        Path baseline = args.length > 6 ? Path.of(args[6]) : null;
        Files.createDirectories(output);
        System.out.println("MEMORY_BEFORE_LOAD " + memory());
        long started = System.nanoTime();
        var service = TritonMetalService.Companion.tryCreateFromEnvironment(args[0],
                System.getenv("TRITON_BACKEND_DIR"), "lfm3", null);
        if (service == null) throw new IllegalStateException("Embedded Triton did not load the model");
        int failures = 0, differences = 0, cancelled = 0, timedOut = 0;
        var pool = Executors.newFixedThreadPool(Math.min(requests, mode.equals("soak") ? 32 : requests));
        var timers = Executors.newScheduledThreadPool(1);
        try (service) {
            System.out.printf(Locale.ROOT, "READY_MS %.1f concurrentGeneration=%s%n",
                    (System.nanoTime() - started) / 1e6, service.getConcurrentGeneration());
            run(service, prompt(0, longPrompt), limit, null, 0);
            System.gc();
            System.out.println("MEMORY_BEFORE_RUN " + memory());
            Object dispatch = dispatcher(service);
            awaitWarmupDrain(dispatch, 15_000);
            long[] before = (long[]) diagnostic(dispatch, "getLifecycleCounts");
            var gate = new CountDownLatch(1);
            var random = new Random(20261206);
            boolean[] cancelPlanned = new boolean[requests];
            List<Future<TritonGenerationResult>> futures = new ArrayList<>();
            long wallStart = System.nanoTime();
            for (int i = 0; i < requests; i++) {
                final int index = i;
                final boolean cancel = mode.equals("soak") && random.nextDouble() < .2 && i % 79 != 0;
                cancelPlanned[i] = cancel;
                final long cancelDelay = 20 + random.nextInt(480);
                futures.add(pool.submit(() -> {
                    gate.await();
                    if (mode.equals("late")) {
                        long remaining = wallStart + index * 200_000_000L - System.nanoTime();
                        if (remaining > 0) TimeUnit.NANOSECONDS.sleep(remaining);
                    }
                    Job job = JobKt.Job((Job) null);
                    var cancellation = cancel
                            ? timers.schedule(() -> job.cancel(null), cancelDelay, TimeUnit.MILLISECONDS) : null;
                    try {
                        return run(service, prompt(index, longPrompt),
                                mode.equals("late") ? LATE_LIMITS[index % LATE_LIMITS.length] : limit, job,
                                mode.equals("soak") && index % 79 == 0 ? 100 : 0);
                    } finally {
                        if (cancellation != null) cancellation.cancel(false);
                        job.cancel(null);
                    }
                }));
            }
            gate.countDown();
            List<Double> totals = new ArrayList<>(), queues = new ArrayList<>(), ttfts = new ArrayList<>(),
                    decodeTtfts = new ArrayList<>(), jni = new ArrayList<>();
            List<String> metricsList = new ArrayList<>();
            long generated = 0;
            int peakActive = 0, promptTokens = 0;
            for (int i = 0; i < requests; i++) {
                TritonGenerationResult result;
                try {
                    result = futures.get(i).get(180, TimeUnit.SECONDS);
                } catch (java.util.concurrent.TimeoutException watchdog) {
                    failures++;
                    Files.writeString(output.resolve(i + ".error"), watchdog.toString());
                    System.out.println("REQ " + i + " FAIL outer watchdog expired: " + watchdog);
                    continue;
                } catch (Exception error) {
                    Throwable cause = error.getCause() == null ? error : error.getCause();
                    boolean expectedTimeout = expectedTimeout(mode, i, error);
                    boolean expectedCancel = mode.equals("soak") && cancelPlanned[i]
                            && cause instanceof java.util.concurrent.CancellationException;
                    if (expectedTimeout) timedOut++;
                    else if (expectedCancel) cancelled++;
                    else failures++;
                    Files.writeString(output.resolve(i + ".error"), cause.toString());
                    System.out.println("REQ " + i + " " + (expectedTimeout ? "TIMEOUT" : expectedCancel ? "CANCELLED" : "FAIL") + " " + cause);
                    continue;
                }
                String metrics = result.getMetricsJson(), reply = result.getReply().toLowerCase(Locale.ROOT);
                String own = WORDS[i % WORDS.length];
                List<String> foreign = new ArrayList<>();
                for (String word : WORDS) if (!word.equals(own) && reply.contains(word)) foreign.add(word);
                boolean ok = reply.contains(own) && foreign.isEmpty();
                if (!ok) failures++;
                Files.writeString(output.resolve(i + ".reply"), result.getReply());
                Files.writeString(output.resolve(i + ".prompt"), prompt(i, longPrompt));
                Files.writeString(output.resolve(i + ".metrics.json"), metrics);
                if (baseline != null) {
                    Path reference = baseline.resolve((mode.equals("soak") ? i % WORDS.length : i) + ".reply");
                    String expected = Files.readString(reference);
                    if (!expected.equals(result.getReply())) {
                        differences++;
                        int first = 0;
                        while (first < Math.min(expected.length(), result.getReply().length())
                                && expected.charAt(first) == result.getReply().charAt(first)) first++;
                        System.out.printf("TEXT_DIFF request=%d firstChar=%d baselineChars=%d actualChars=%d%n",
                                i, first, expected.length(), result.getReply().length());
                    }
                }
                metricsList.add(metrics);
                generated += (long) number(metrics, "generated_tokens");
                promptTokens = Math.max(promptTokens, (int) number(metrics, "prompt_tokens"));
                peakActive = Math.max(peakActive, (int) number(metrics, "peak_active_sequences"));
                totals.add(number(metrics, "total_ms")); queues.add(number(metrics, "queue_ms"));
                ttfts.add(number(metrics, "ttft_ms")); decodeTtfts.add(number(metrics, "decode_ttft_ms"));
                jni.add(result.getJniRoundTripMs());
                if (Math.abs(number(metrics, "ttft_ms") - number(metrics, "queue_ms") - number(metrics, "decode_ttft_ms")) > .001)
                    failures++;
                System.out.printf(Locale.ROOT,
                        "REQ %d %s gen=%.0f queue=%.1f ttft=%.1f decode_ttft=%.1f total=%.1f peak=%.0f order=%.0f enqueue_at=%.3f admission_at=%.3f first_at=%.3f completion_at=%.3f%n",
                        i, ok ? "OK" : "BAD", number(metrics, "generated_tokens"), number(metrics, "queue_ms"),
                        number(metrics, "ttft_ms"), number(metrics, "decode_ttft_ms"), number(metrics, "total_ms"),
                        number(metrics, "peak_active_sequences"), number(metrics, "admission_order"),
                        number(metrics, "enqueue_at_ms"), number(metrics, "admission_at_ms"),
                        number(metrics, "first_token_at_ms"), number(metrics, "completion_at_ms"));
            }
            double wallMs = (System.nanoTime() - wallStart) / 1e6;
            // Wait for native release/final callbacks after client cancellation, with a bounded deadline.
            long deadline = System.nanoTime() + TimeUnit.SECONDS.toNanos(15);
            while ((int) diagnostic(dispatch, "getPendingRequests") != 0 && System.nanoTime() < deadline) Thread.sleep(10);
            long[] after = (long[]) diagnostic(dispatch, "getLifecycleCounts");
            for (int i = 0; i < after.length; i++) after[i] -= before[i];
            int pending = (int) diagnostic(dispatch, "getPendingRequests");
            System.out.println("LIFECYCLE submitted,final,released,duplicateFinal=" + Arrays.toString(after) + " pending=" + pending);
            if (pending != 0 || after[0] != requests || after[1] != requests || after[2] != requests || after[3] != 0) failures++;
            int lateJoins = 0;
            for (String m : metricsList) {
                double admission = number(m, "admission_at_ms");
                for (String other : metricsList)
                    if (number(other, "first_token_at_ms") < admission && admission < number(other, "completion_at_ms")) {
                        lateJoins++;
                        break;
                    }
            }
            if (mode.equals("late") && baseline != null && lateJoins == 0) failures++;
            System.out.printf(Locale.ROOT,
                    "SUMMARY requests=%d successes=%d cancelled=%d timedOut=%d prompt=%s maxPromptTokens=%d failures=%d fullTextDifferences=%d wallMs=%.1f aggregateTokPerSec=%.1f peakActive=%d lateJoins=%d%n",
                    requests, totals.size(), cancelled, timedOut, args[2], promptTokens, failures, differences,
                    wallMs, 1000.0 * generated / wallMs, peakActive, lateJoins);
            System.out.println("LATENCY_TOTAL_MS " + stats(totals));
            System.out.println("LATENCY_JNI_MS " + stats(jni));
            System.out.println("QUEUE_MS " + stats(queues));
            System.out.println("TTFT_MS " + stats(ttfts));
            System.out.println("DECODE_TTFT_MS " + stats(decodeTtfts));
            System.gc();
            System.out.println("MEMORY_AFTER_RUN " + memory());
        } finally {
            pool.shutdownNow();
            timers.shutdownNow();
        }
        System.gc();
        System.out.println("MEMORY_AFTER_CLOSE " + memory());
        if (failures > 0) System.exit(1);
    }
}
