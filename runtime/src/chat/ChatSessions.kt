package org.gsio.kkt.runtime

import kotlinx.coroutines.Job
import java.util.UUID
import java.util.concurrent.ConcurrentHashMap
import java.util.concurrent.atomic.AtomicReference

/** Session lifecycle operations exposed by [ChatService]. */
interface ChatSessions {
    fun clearSession(sessionId: String): Boolean

    fun newSessionId(): String

    fun stopGeneration(sessionId: String)

    fun registerJob(
        sessionId: String,
        job: Job,
    )
}

internal class ChatSessionState : ChatSessions {
    private val sessions = ConcurrentHashMap<String, ArrayDeque<Pair<String, String>>>()
    private val activeJobs = ConcurrentHashMap<String, AtomicReference<Job?>>()

    override fun clearSession(sessionId: String): Boolean {
        stopGeneration(sessionId)
        return sessions.remove(sessionId) != null
    }

    override fun newSessionId(): String = "session-${UUID.randomUUID().toString().take(SESSION_ID_LENGTH)}"

    override fun stopGeneration(sessionId: String) {
        activeJobs[sessionId]?.getAndSet(null)?.cancel()
    }

    override fun registerJob(
        sessionId: String,
        job: Job,
    ) {
        activeJobs.getOrPut(sessionId) { AtomicReference(null) }.getAndSet(job)?.cancel()
        job.invokeOnCompletion {
            activeJobs[sessionId]?.compareAndSet(job, null)
        }
    }

    fun history(sessionId: String): ArrayDeque<Pair<String, String>> = sessions.computeIfAbsent(sessionId) { ArrayDeque() }

    fun close() {
        sessions.keys.forEach { stopGeneration(it) }
    }
}

private const val SESSION_ID_LENGTH = 8
