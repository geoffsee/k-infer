package org.gsio.kkt

interface Platform {
    val name: String
}

expect fun getPlatform(): Platform
