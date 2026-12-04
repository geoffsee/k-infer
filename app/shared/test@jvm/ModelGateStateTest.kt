package org.gsio.kkt

import kotlinx.coroutines.runBlocking
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertNotNull
import kotlin.test.assertNull

class ModelGateStateTest {
    @Test
    fun initialAndStreamedTerminalStates(): Unit =
        runBlocking {
            MockChat().use { mock ->
                for (terminal in listOf("ready", "failed", "cancelled", "idle")) {
                    mock.health = mock.health.copy(modelLoad = ModelLoadProgress(state = terminal))
                    val state = ModelGateState(mock.client, false)
                    state.load()
                    assertEquals(if (terminal == "failed") GatePhase.Failed else GatePhase.Ready, state.phase)
                }
                mock.health = mock.health.copy(modelLoad = null)
                ModelGateState(mock.client, false).also {
                    it.load()
                    assertEquals(GatePhase.Ready, it.phase)
                }
                for (terminal in listOf("ready", "failed", "cancelled")) {
                    for (allow in listOf(true, false)) {
                        mock.health = mock.health.copy(modelLoad = ModelLoadProgress(state = "loading"))
                        mock.loadStream = "{\"state\":\"loading\"}\n{\"state\":\"$terminal\"}\n"
                        val state = ModelGateState(mock.client, allow)
                        state.load()
                        val expected = if (!allow && terminal != "ready") GatePhase.Failed else GatePhase.Ready
                        assertEquals(expected, state.phase)
                        assertEquals(terminal, state.progress?.state)
                    }
                }
                mock.loadStream = "{\"state\":\"loading\"}\n"
                ModelGateState(mock.client, false).also {
                    it.load()
                    assertEquals(GatePhase.Ready, it.phase)
                }
            }
        }

    @Test
    fun retriesAndActions() =
        runBlocking {
            MockChat().use { mock ->
                mock.failingPaths = setOf("/health")
                val state = ModelGateState(mock.client, true, maxAttempts = 2, retryDelayMs = 0)
                state.load()
                assertEquals(GatePhase.Failed, state.phase)
                assertNotNull(state.error)
                val actions = gateActions(state, true) {}
                actions.onRetry!!.invoke()
                assertEquals(1, state.generation)
                actions.onContinueAnyway!!.invoke()
                assertEquals(GatePhase.Ready, state.phase)
                assertNull(gateActions(state, true) {}.onRetry)
                state.phase = GatePhase.WaitingServer
                assertNotNull(gateActions(state, true) {}.onRetry)
                state.error = null
                assertNull(gateActions(state, true) {}.onRetry)
                state.phase = GatePhase.LoadingModel
                var cancelled = false
                gateActions(state, false) { cancelled = true }.onCancel!!.invoke()
                assertEquals(true, cancelled)
                state.phase = GatePhase.Failed
                assertNull(gateActions(state, false) {}.onContinueAnyway)
                mock.failingPaths = emptySet()
                state.load()
                assertEquals(GatePhase.Ready, state.phase)
                assertNull(state.error)
            }
        }
}
