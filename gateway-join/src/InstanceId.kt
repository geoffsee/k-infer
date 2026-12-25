package org.gsio.kkt.join

import java.nio.file.Files
import java.util.UUID

/** Returns the configured instance id, else the persisted one, else creates and persists a new one. */
internal fun resolveInstanceId(options: JoinOptions): String {
    options.instanceId?.let { return it }
    val file = options.instanceIdFile
    val saved = if (Files.isRegularFile(file)) Files.readString(file).trim() else ""
    return saved.ifEmpty {
        UUID.randomUUID().toString().also { id ->
            file.toAbsolutePath().parent?.let { Files.createDirectories(it) }
            Files.writeString(file, id)
        }
    }
}
