package org.gsio.kkt

class PlatformJvm : Platform {
    override val name: String = "Java ${System.getProperty("java.version")}"
}

actual fun getPlatform(): Platform = PlatformJvm()

private fun preferences() =
    java.util.prefs.Preferences
        .userRoot()
        .node("org/gsio/k-infer")

internal actual fun readThemeName(): String? = runCatching { preferences().get("theme", null) }.getOrNull()

internal actual fun saveThemeName(name: String) {
    runCatching { preferences().put("theme", name) }
}
