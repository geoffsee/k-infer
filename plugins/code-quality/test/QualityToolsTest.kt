package org.gsio.kinfer.quality

import java.nio.file.Files
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertFalse
import kotlin.test.assertTrue

class QualityToolsTest {
    private val abcDigest = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"

    @Test
    fun verifiesDownloadsAndReusesValidCache() {
        withTemporaryDirectory { root ->
            val target = root.resolve("cache/tool.jar")
            provision(target, abcDigest) { Files.writeString(it, "abc") }
            assertEquals(abcDigest, digest(target))
            provision(target, abcDigest) { error("Valid cache must not download") }
            assertEquals("abc", Files.readString(target))
        }
    }

    @Test
    fun replacesTamperedCache() {
        withTemporaryDirectory { root ->
            val target = root.resolve("tool.jar")
            Files.writeString(target, "tampered")
            provision(target, abcDigest) { Files.writeString(it, "abc") }
            assertEquals("abc", Files.readString(target))
            Files.list(root).use { assertEquals(listOf(target), it.toList()) }
        }
    }

    @Test
    fun rejectsWrongChecksumsAndCleansPartialDownloads() {
        withTemporaryDirectory { root ->
            val target = root.resolve("tool.jar")
            assertFailsWith<IllegalStateException> {
                provision(target, abcDigest) { Files.writeString(it, "wrong bytes") }
            }
            assertFalse(Files.exists(target))
            Files.list(root).use { assertEquals(0, it.count()) }
        }
    }

    @Test
    fun failedDownloadPreservesExistingFileAndCleansTemporaryFiles() {
        withTemporaryDirectory { root ->
            val target = root.resolve("tool.jar")
            Files.writeString(target, "original")
            assertFailsWith<IllegalStateException> {
                provision(target, abcDigest) { error("Offline") }
            }
            assertEquals("original", Files.readString(target))
            Files.list(root).use { assertEquals(listOf(target), it.toList()) }
        }
    }

    @Test
    fun digestsLargeFilesAcrossBufferBoundaries() {
        withTemporaryDirectory { root ->
            val target = root.resolve("large")
            Files.writeString(target, "a".repeat(1_000_000))
            assertEquals("cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0", digest(target))
        }
    }

    @Test
    fun versionsAndDigestsArePinned() {
        assertTrue(KTLINT_ARTIFACT.endsWith("/ktlint-cli-1.8.0-all.jar"))
        assertTrue(DETEKT_ARTIFACT.endsWith("/detekt-cli-1.23.8-all.jar"))
        listOf(KTLINT_SHA, DETEKT_SHA).forEach { assertTrue(it.matches(Regex("[0-9a-f]{64}"))) }
    }
}
