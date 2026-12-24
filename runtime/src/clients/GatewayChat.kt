package org.gsio.kkt.runtime

import kotlinx.coroutines.CancellationException
import org.gsio.kkt.gateway.GatewayClient
import org.gsio.kkt.gateway.GatewayException
import org.gsio.kkt.gateway.OpenAiMessage

/** Chat completions through the configured [GatewayClient]. */
internal class GatewayChat(
    val config: GatewayConfig,
    private val client: GatewayClient =
        GatewayClient(config.baseUrl, config.apiKey, config.instanceId, config.affinityKey),
) : AutoCloseable {
    // Transport errors can carry the private gateway address, so they are replaced, not wrapped.
    @Suppress("TooGenericExceptionCaught", "SwallowedException")
    suspend fun complete(
        input: ChatInput,
        temperature: Double?,
        maxTokens: Int?,
    ): String {
        val messages =
            buildList {
                add(OpenAiMessage(role = "system", content = input.system))
                input.history.forEach { (role, text) -> add(OpenAiMessage(role = role, content = text)) }
                add(OpenAiMessage(role = "user", content = input.user))
            }
        return try {
            client.completeChat(config.model, messages, temperature, maxTokens)
        } catch (error: CancellationException) {
            throw error
        } catch (error: GatewayException) {
            error("Gateway request failed with status ${error.status}")
        } catch (error: Exception) {
            error("Could not reach the gateway; check the local gateway settings")
        }
    }

    override fun close() {
        client.close()
    }
}
