package org.gsio.kkt

class PlatformWasmJs : Platform {
    override val name: String = "Web with Kotlin/Wasm"
}

actual fun getPlatform(): Platform = PlatformWasmJs()
