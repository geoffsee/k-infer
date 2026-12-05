package org.gsio.kinfer.nativetools

class UsageException(
    message: String,
) : IllegalArgumentException(message)

/** Parsed `--name value`, `--name=value`, and flag options plus positional arguments. */
class CommandLine(
    val positional: List<String>,
    private val options: Map<String, List<String>>,
    private val flags: Set<String>,
) {
    fun value(name: String): String? = options[name]?.last()

    fun values(name: String): List<String> = options[name].orEmpty()

    fun flag(name: String): Boolean = name in flags

    companion object {
        /** [valued] maps every accepted spelling (such as `-m` and `--module`) to its canonical option name. */
        fun parse(
            args: List<String>,
            valued: Map<String, String>,
            flags: Set<String> = emptySet(),
        ): CommandLine {
            val positional = mutableListOf<String>()
            val options = LinkedHashMap<String, MutableList<String>>()
            val seenFlags = mutableSetOf<String>()
            var index = 0
            while (index < args.size) {
                val arg = args[index++]
                val name = arg.substringBefore('=')
                val inline = if ('=' in arg) arg.substringAfter('=') else null
                when {
                    arg.length < 2 || !arg.startsWith("-") -> {
                        positional += arg
                    }

                    name in flags && inline == null -> {
                        seenFlags += name
                    }

                    name in valued -> {
                        val value = inline ?: args.getOrNull(index++) ?: throw UsageException("argument $name: expected one argument")
                        options.getOrPut(valued.getValue(name)) { mutableListOf() } += value
                    }

                    else -> {
                        throw UsageException("unrecognized arguments: $arg")
                    }
                }
            }
            return CommandLine(positional, options, seenFlags)
        }
    }
}
