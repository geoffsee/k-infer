package org.gsio.kkt

class PlatformJvm : Platform {
    override val name: String = "Java ${System.getProperty("java.version")}"
}

actual fun getPlatform(): Platform = PlatformJvm()
