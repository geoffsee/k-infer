package org.gsio.kkt

import java.nio.file.Path
import kotlin.io.path.isRegularFile

private const val BUNDLED_JAR = "server/k-infer-server.jar"

/** The server jar shipped inside a packaged app, started with the app's own Java runtime. */
data class BundledServer(
    val jar: Path,
    val java: Path,
    /** Working directory: holds .env.secrets, .env.join and models. */
    val dataDir: Path,
) {
    companion object {
        fun find(
            appPath: String? = System.getProperty("jpackage.app-path"),
            jarOverride: String? = System.getenv("K_INFER_SERVER_JAR"),
            home: String? = System.getenv("K_INFER_HOME"),
            userHome: String = System.getProperty("user.home"),
            javaHome: String = System.getProperty("java.home"),
        ): BundledServer? {
            // macOS: <app>/Contents/MacOS/<launcher> beside <app>/Contents/server.
            val packaged =
                appPath?.let {
                    Path
                        .of(it)
                        .parent
                        ?.parent
                        ?.resolve(BUNDLED_JAR)
                }
            val jar =
                listOfNotNull(jarOverride?.takeIf { it.isNotBlank() }?.let(Path::of), packaged)
                    .firstOrNull { it.isRegularFile() } ?: return null
            val windows = System.getProperty("os.name").startsWith("Windows")
            val bundledJava = Path.of(javaHome, "bin", if (windows) "java.exe" else "java")
            val dataDir = home?.takeIf { it.isNotBlank() }?.let(Path::of) ?: Path.of(userHome, ".config", "k-infer")
            return BundledServer(jar, if (bundledJava.isRegularFile()) bundledJava else Path.of("java"), dataDir)
        }
    }
}
