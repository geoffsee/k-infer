package org.gsio.kinfer.nativebuild

import org.jetbrains.amper.plugins.Configurable

@Configurable
interface Settings {
    val mode: String get() = "none"
    val bundles: String get() = "../native/bundles"
    val target: String get() = "macos-arm64-metal"
}
