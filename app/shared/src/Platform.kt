package org.gsio.kkt

interface Platform {
    val name: String
}

expect fun getPlatform(): Platform

internal expect fun readThemeName(): String?

internal expect fun saveThemeName(name: String)
