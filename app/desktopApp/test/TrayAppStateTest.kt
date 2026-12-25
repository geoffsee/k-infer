package org.gsio.kkt

import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFalse
import kotlin.test.assertTrue

class TrayAppStateTest {
    private val commands = RecordingCommands()

    @Test
    fun closingHidesToTheTrayWithoutStoppingAnything() {
        val state = TrayAppState(traySupported = true, commands)
        state.onWindowCloseRequest()
        assertFalse(state.isWindowVisible)
        state.showWindow()
        assertTrue(state.isWindowVisible)
        state.toggleWindow()
        assertFalse(state.isWindowVisible)
        assertEquals(emptyList(), commands.calls)
    }

    @Test
    fun closingWithoutATrayQuits() {
        val state = TrayAppState(traySupported = false, commands)
        state.onWindowCloseRequest()
        assertTrue(state.isWindowVisible)
        assertEquals(listOf("quit"), commands.calls)
    }

    @Test
    fun indicatorFollowsServerAndGateway() {
        assertEquals(Indicator.HEALTHY, indicatorFor(snapshot(gateway = "CONNECTED")))
        assertEquals(Indicator.LOCAL, indicatorFor(snapshot()))
        assertEquals(Indicator.LOCAL, indicatorFor(snapshot(gateway = "STOPPED")))
        assertEquals(Indicator.BUSY, indicatorFor(snapshot(gateway = "RECONNECTING")))
        assertEquals(Indicator.BUSY, indicatorFor(snapshot(ServerState.STARTING)))
        assertEquals(Indicator.BUSY, indicatorFor(snapshot().copy(modelLoading = true)))
        assertEquals(Indicator.ERROR, indicatorFor(snapshot(gateway = "FATAL")))
        assertEquals(Indicator.ERROR, indicatorFor(snapshot(ServerState.STOPPED)))
        assertEquals(Indicator.ERROR, indicatorFor(snapshot(ServerState.FAILED)))
    }

    @Test
    fun eachIndicatorHasItsOwnColor() {
        assertEquals(
            Indicator.entries.size,
            Indicator.entries
                .map(::indicatorColor)
                .toSet()
                .size,
        )
    }

    @Test
    fun tooltipCombinesStatusLines() {
        val state = TrayAppState(traySupported = true, commands)
        state.snapshot = snapshot(gateway = "CONNECTED").copy(modelName = "tiny")
        assertEquals("k-infer — Server: Running · tiny — Gateway: Connected · desk", state.tooltip)
        assertEquals(Indicator.HEALTHY, state.indicator)
    }
}
