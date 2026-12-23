@file:OptIn(kotlin.js.ExperimentalWasmJsInterop::class)

package org.gsio.kkt

class PlatformWasmJs : Platform {
    override val name: String = "Web with Kotlin/Wasm"
}

actual fun getPlatform(): Platform = PlatformWasmJs()

internal actual fun readThemeName(): String? =
    js("""(() => { try { return window.localStorage.getItem('k-infer.theme'); } catch (_) { return null; } })()""")

internal actual fun saveThemeName(name: String): Unit =
    js("""(() => { try { window.localStorage.setItem('k-infer.theme', name); } catch (_) {} })()""")
