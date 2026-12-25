package org.gsio.kkt.server

import io.ktor.serialization.kotlinx.json.json
import io.ktor.server.application.Application
import io.ktor.server.application.ApplicationStopped
import io.ktor.server.application.install
import io.ktor.server.engine.embeddedServer
import io.ktor.server.netty.Netty
import io.ktor.server.plugins.contentnegotiation.ContentNegotiation
import io.ktor.server.plugins.cors.routing.CORS
import io.ktor.server.routing.route
import io.ktor.server.routing.routing
import kotlinx.serialization.json.Json
import org.gsio.kkt.runtime.ChatService
import org.gsio.kkt.runtime.KInferConfig
import org.gsio.kkt.runtime.KInferRuntime
import org.gsio.kkt.runtime.OpenAiCompatService
import org.gsio.kkt.runtime.PreferredBackend

private const val SERVER_PORT = 8080

fun main() {
    val runtime = KInferRuntime.start(config = KInferConfig.fromEnv())
    val server =
        embeddedServer(
            Netty,
            port = SERVER_PORT,
            host = "0.0.0.0",
            module = { module(runtime) },
        )
    embeddedJoinOptions(SERVER_PORT)?.let(server::runGatewayJoin)
    server.start(wait = true)
}

fun Application.module(
    runtime: KInferRuntime =
        KInferRuntime.start(
            config = KInferConfig(backend = PreferredBackend.Echo),
            startMetalAsync = false,
        ),
) {
    module(runtime.chat, runtime.openAiCompat(), onClose = { runtime.close() })
}

fun Application.module(
    chat: ChatService,
    openAi: OpenAiCompatService = OpenAiCompatService(chat),
    onClose: () -> Unit = { chat.close() },
) {
    val json =
        Json {
            encodeDefaults = true
            ignoreUnknownKeys = true
        }

    monitor.subscribe(ApplicationStopped) {
        onClose()
    }
    install(ContentNegotiation) {
        json(json)
    }
    install(CORS) {
        anyHost()
    }
    routing {
        installManagementRoutes(chat, json)
        installChatRoutes(chat, json)
        // `/ai/v1` is the legacy edge-inference-server prefix, still forwarded by the gateway join client.
        listOf("/v1", "/ai/v1").forEach { prefix ->
            route(prefix) {
                installModelRoutes(openAi)
                installChatCompletionRoute(openAi)
                installResponseRoutes(openAi)
                installEmbeddingAndImageRoutes(openAi)
            }
        }
    }
}
