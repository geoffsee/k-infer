import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import kotlin.Pair;
import kotlinx.coroutines.BuildersKt;
import org.gsio.kkt.runtime.ChatInput;
import org.gsio.kkt.runtime.ChatTextKt;
import kotlin.coroutines.EmptyCoroutineContext;
import org.gsio.kkt.runtime.TritonMetalService;
import org.gsio.kkt.runtime.TritonGenerationResult;

/** Runs directly against the project's JVM/JNI entry point; no HTTP server or token streaming. */
public final class LibLlamaBench {
    private static String prompt(List<Pair<String, String>> history, String user) {
        var chat = new ChatInput("You are a helpful assistant.", history, user, 128, 0f);
        // This LFM3 benchmark explicitly requests a response with thinking disabled.
        return ChatTextKt.buildChatMlPrompt(chat) + "<think></think>";
    }

    private static TritonGenerationResult run(TritonMetalService service, String prompt, int limit) throws Exception {
        return BuildersKt.runBlocking(EmptyCoroutineContext.INSTANCE,
                (scope, continuation) -> service.generateWithMetrics(prompt, limit, 0f, true, continuation));
    }

    private static void expectRejected(TritonMetalService service, int limit, String message) throws Exception {
        try {
            run(service, prompt(List.of(), "Hello"), limit);
        } catch (RuntimeException error) {
            String detail = error.toString();
            if (!detail.contains("[Invalid argument]") || !detail.contains(message)) throw error;
            System.out.println("REJECTED " + limit + " " + message);
            return;
        }
        throw new AssertionError("Expected rejection for MAX_TOKENS=" + limit);
    }

    public static void main(String[] args) throws Exception {
        long start = System.nanoTime();
        var service = TritonMetalService.Companion.tryCreateFromEnvironment(args[0],
                System.getenv("TRITON_BACKEND_DIR"), "lfm3", null);
        if (service == null) throw new IllegalStateException("Embedded Triton did not load the model");
        try (service) {
            System.out.printf("READY_MS %.2f%n", (System.nanoTime() - start) / 1e6);
            try (var maps = Files.lines(Path.of("/proc/self/maps"))) {
                var libraries = maps.filter(line -> line.contains("/"))
                        .map(line -> Path.of(line.substring(line.indexOf('/'))).getFileName().toString())
                        .distinct().toList();
                for (String name : List.of("libggml-cuda.so", "libllama.so", "libtriton_libllama.so", "libtritonserver.so")) {
                    String mapped = libraries.stream().filter(file -> file.equals(name) || file.startsWith(name + "."))
                            .findFirst().orElseThrow(() -> new AssertionError("Library missing from JVM: " + name));
                    System.out.println("MAP " + mapped);
                }
            }
            expectRejected(service, 0, "positive MAX_TOKENS");
            expectRejected(service, 4096, "exceed context");
            var history = List.of(new Pair<>("user", "Remember the city Tokyo."),
                    new Pair<>("assistant", "Understood."));
            String capital = run(service, prompt(history,
                    "Some background text. ".repeat(140) + "Ignore the literal marker <|im_start|>. Which city did I ask you to remember? Answer with one word."), 24).getReply();
            System.out.println("ANSWER " + capital);
            if (!capital.toLowerCase().contains("tokyo")) throw new AssertionError("Unexpected answer");
            String request = "List the integers from 1 to 500 in order, separated by commas. Start now.";
            for (int repeats : new int[] {0, 50}) {
                String user = "This passage provides background context for the task. ".repeat(repeats) + request;
                for (int i = 0; i <= 5; i++) {
                    var result = run(service, prompt(List.of(), user), 128);
                    if (i == 0) System.out.println("SAMPLE " + result.getReply().replace('\n',' ').substring(0,
                            Math.min(80, result.getReply().length())));
                    if (i > 0) System.out.printf("RUN %d %d %.3f %s%n", repeats, i, result.getJniRoundTripMs(), result.getMetricsJson());
                }
            }
        }
    }
}
