package org.gsio.kinfer.jpackage

import org.jetbrains.amper.plugins.Configurable
import org.jetbrains.amper.plugins.EnumValue

@Configurable
interface JPackageSettings {
    /** Name of the app; also the name of the produced `.app`, `.exe` or installer. */
    val appName: String

    val appVersion: String get() = "1.0.0"

    val type: PackageType get() = PackageType.AppImage

    val vendor: String?

    /** macOS bundle identifier, e.g. `com.example.myapp`. */
    val macPackageIdentifier: String?

    /** Icon file relative to the module (`.icns` on macOS, `.ico` on Windows, `.png` on Linux). */
    val icon: String?

    /** Options passed to the packaged app's JVM. */
    val javaOptions: List<String> get() = emptyList()

    /** Replaces jpackage's default jlink options. Omit `--strip-native-commands` to keep `bin/java`. */
    val jlinkOptions: String?

    /** Directories, relative to the module, copied into the image. Missing ones are skipped. */
    val appContent: List<String> get() = emptyList()
}

/** Output types supported by jpackage. Installer types only work on the OS that produces them. */
enum class PackageType(
    val jpackageName: String,
) {
    @EnumValue("app-image")
    AppImage("app-image"),

    @EnumValue("dmg")
    Dmg("dmg"),

    @EnumValue("pkg")
    Pkg("pkg"),

    @EnumValue("msi")
    Msi("msi"),

    @EnumValue("exe")
    Exe("exe"),

    @EnumValue("deb")
    Deb("deb"),

    @EnumValue("rpm")
    Rpm("rpm"),
}
