import java.util.concurrent.ExecutionException;
import java.util.concurrent.TimeoutException;

/** Native-free checks, compiled with the same runtime classpath as the benchmark. */
class LibLlamaConcurrencyBenchTest {
    public static final class Dispatcher {
        private int pending;
        private final boolean stuck;
        Dispatcher(int pending, boolean stuck) { this.pending = pending; this.stuck = stuck; }
        public int getPendingRequests() {
            int result = pending;
            if (!stuck && pending > 0) pending--;
            return result;
        }
    }

    private static void check(boolean value, String message) {
        if (!value) throw new AssertionError(message);
    }

    public static void main(String[] args) throws Exception {
        check(!LibLlamaConcurrencyBench.expectedTimeout("soak", 0, new TimeoutException("watchdog")),
                "outer watchdog is never an expected client deadline");
        var timeout = new ExecutionException(new TimeoutException("service deadline"));
        check(LibLlamaConcurrencyBench.expectedTimeout("soak", 0, timeout), "planned propagated timeout");
        check(LibLlamaConcurrencyBench.expectedTimeout("soak", 79, timeout), "next planned timeout");
        check(!LibLlamaConcurrencyBench.expectedTimeout("soak", 1, timeout), "unplanned timeout");
        check(!LibLlamaConcurrencyBench.expectedTimeout("sweep", 0, timeout), "sweep timeout");
        var dispatcher = new Dispatcher(3, false);
        LibLlamaConcurrencyBench.awaitWarmupDrain(dispatcher, 1000);
        check(dispatcher.getPendingRequests() == 0, "warmup release precedes lifecycle snapshot");
        boolean failed = false;
        try {
            LibLlamaConcurrencyBench.awaitWarmupDrain(new Dispatcher(1, true), 20);
        } catch (IllegalStateException expected) {
            failed = true;
        }
        check(failed, "warmup drain has a bounded failure");
        System.out.println("PASSED benchmark timeout and warmup regressions");
    }
}
