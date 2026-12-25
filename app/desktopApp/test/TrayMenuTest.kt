package org.gsio.kkt

import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFalse
import kotlin.test.assertNull
import kotlin.test.assertTrue

class TrayMenuTest {
    private val commands = RecordingCommands()
    private val state = TrayAppState(traySupported = true, commands)

    private fun labels() =
        state.menuItems.map {
            when (it) {
                is TrayMenuItem.Action -> it.label
                is TrayMenuItem.Label -> it.text
                TrayMenuItem.Separator -> "-"
            }
        }

    @Test
    fun ownedServerWithGatewayShowsEveryControl() {
        state.snapshot = snapshot(gateway = "CONNECTED")
        assertEquals(
            listOf(
                "Server: Running",
                "Gateway: Connected · desk",
                "Hide Chat",
                "Copy Local API URL",
                "-",
                "Start Server",
                "Stop Server",
                "Restart Server",
                "Reconnect Gateway",
                "Pause Gateway Join",
                "-",
                "Quit k-infer",
            ),
            labels(),
        )
        assertFalse(state.action("Start Server").enabled)
        listOf("Copy Local API URL", "Stop Server", "Restart Server", "Reconnect Gateway", "Pause Gateway Join", "Quit k-infer")
            .forEach { state.action(it).onClick() }
        assertEquals(listOf("copy http://localhost:8080/v1", "stop", "restart", "reconnect", "pause", "quit"), commands.calls)
        state.action("Hide Chat").onClick()
        assertEquals("Show Chat", state.action("Show Chat").label)
    }

    @Test
    fun pausedGatewayOffersResume() {
        state.snapshot = snapshot(gateway = "STOPPED")
        assertFalse(state.action("Reconnect Gateway").enabled)
        state.action("Resume Gateway Join").onClick()
        assertEquals(listOf("resume"), commands.calls)
    }

    @Test
    fun stoppedServerCanOnlyBeStarted() {
        state.snapshot = snapshot(ServerState.STOPPED, Ownership.ATTACHED)
        assertTrue(state.action("Start Server").enabled)
        assertFalse(state.action("Stop Server").enabled)
        assertFalse(state.action("Restart Server").enabled)
        state.action("Start Server").onClick()
        assertEquals(listOf("start"), commands.calls)
    }

    @Test
    fun startingServerCanBeStopped() {
        state.snapshot = snapshot(ServerState.STARTING, Ownership.ATTACHED)
        assertTrue(state.action("Stop Server").enabled)
        assertFalse(state.action("Start Server").enabled)
    }

    @Test
    fun attachedServerIsNeverOfferedStop() {
        state.snapshot = snapshot(ownership = Ownership.ATTACHED)
        assertTrue("Server controls: Attached (external)" in labels())
        assertFalse(labels().any { it == "Stop Server" || it == "Restart Server" })
    }

    @Test
    fun remoteServerHasNoControls() {
        state.snapshot = snapshot(ownership = Ownership.REMOTE, gateway = "CONNECTED")
        assertEquals(
            listOf("Remote server: Running", "Gateway: Connected · desk", "Hide Chat", "Copy Local API URL", "-", "Quit k-infer"),
            labels(),
        )
    }

    @Test
    fun statusLinesDescribeModelAndGateway() {
        val running = snapshot().copy(modelName = "tiny")
        assertEquals("Server: Running · loading tiny 40%", serverStatusLine(running.copy(modelLoading = true, loadPercent = 40)))
        assertEquals("Server: Running · tiny failed to load", serverStatusLine(running.copy(loadFailed = true)))
        assertEquals("Server: Running · tiny not ready", serverStatusLine(running.copy(modelReady = false)))
        assertEquals("Server: Starting…", serverStatusLine(snapshot(ServerState.STARTING)))
        assertEquals("Server: Failed", serverStatusLine(snapshot(ServerState.FAILED)))
        assertEquals("Gateway: Reconnecting (attempt 2)… · desk", gatewayStatusLine(snapshot(gateway = "RECONNECTING")))
        assertEquals("Gateway: Error (connection_failed) · desk", gatewayStatusLine(snapshot(gateway = "FATAL")))
        assertEquals("Gateway: Connecting… · desk", gatewayStatusLine(snapshot(gateway = "CONNECTING")))
        assertNull(gatewayStatusLine(snapshot()))
        assertNull(gatewayStatusLine(snapshot().copy(gateway = gatewayStatus("DISABLED", enabled = false))))
    }
}
