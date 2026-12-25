package org.gsio.kkt

import java.io.IOException
import java.nio.channels.FileChannel
import java.nio.channels.OverlappingFileLockException
import java.nio.file.Files
import java.nio.file.Path
import java.nio.file.StandardOpenOption

/** Held for the life of the process so a second launch does not add a second tray icon. */
internal class SingleInstanceLock private constructor(
    private val channel: FileChannel?,
) : AutoCloseable {
    override fun close() {
        channel?.close()
    }

    companion object {
        fun defaultPaths(): List<Path> =
            listOf(
                Path.of(System.getProperty("user.home"), ".config", "k-infer", "desktop.lock"),
                Path.of(System.getProperty("java.io.tmpdir"), "k-infer-desktop.lock"),
            )

        /** Null when another instance holds the lock. The first path that can be opened decides. */
        fun acquire(paths: List<Path> = defaultPaths()): SingleInstanceLock? {
            // Nowhere to put a lock file: run rather than refuse to start.
            val channel = paths.firstNotNullOfOrNull(::open) ?: return SingleInstanceLock(null)
            val held =
                try {
                    channel.tryLock() != null
                } catch (_: OverlappingFileLockException) {
                    false
                }
            if (!held) channel.close()
            return if (held) SingleInstanceLock(channel) else null
        }

        private fun open(path: Path): FileChannel? =
            try {
                path.parent?.let(Files::createDirectories)
                FileChannel.open(path, StandardOpenOption.CREATE, StandardOpenOption.WRITE)
            } catch (_: IOException) {
                null
            }
    }
}
