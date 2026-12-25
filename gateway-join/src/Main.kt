package org.gsio.kkt.join

import kotlinx.coroutines.runBlocking
import org.slf4j.LoggerFactory
import kotlin.system.exitProcess

private val flags =
    mapOf(
        "--gateway" to "GATEWAY_URL",
        "--token" to "JOIN_TOKEN",
        "--local" to "LOCAL_BASE",
        "--upstream-user-id" to "UPSTREAM_USER_ID",
        "--upstream-timeout-secs" to "UPSTREAM_TIMEOUT_SECS",
        "--name" to "INSTANCE_NAME",
        "--instance-id" to "INSTANCE_ID",
        "--instance-id-file" to "INSTANCE_ID_FILE",
    )

/** Parses `--flag value` and `--flag=value` into the matching environment keys. */
internal fun parseArguments(arguments: List<String>): Map<String, String> {
    val values = mutableMapOf<String, String>()
    val iterator = arguments.iterator()
    while (iterator.hasNext()) {
        val argument = iterator.next()
        val flag = argument.substringBefore('=')
        val key =
            flags[flag]
                ?: throw IllegalArgumentException("Unknown option; expected one of ${flags.keys.joinToString()}")
        values[key] =
            if ('=' in argument) {
                argument.substringAfter('=')
            } else {
                require(iterator.hasNext()) { "Missing value for $flag" }
                val value = iterator.next()
                // A following flag means this option's value was omitted (avoids treating secrets as flags).
                require(value.substringBefore('=') !in flags) { "Missing value for $flag" }
                value
            }
    }
    return values
}

/** Join-only mode: proxies the gateway to whatever serves LOCAL_BASE. */
fun main(args: Array<String>) {
    val log = LoggerFactory.getLogger("org.gsio.kkt.join")
    attempt {
        val options =
            requireNotNull(JoinOptions.fromEnv(overrides = parseArguments(args.toList()))) {
                "Missing join token. Set JOIN_TOKEN (environment or .env.join) or pass --token"
            }
        runBlocking { GatewayJoinClient(options).run() }
    }.onFailure {
        log.error(it.message)
        exitProcess(1)
    }
}
