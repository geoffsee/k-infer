package org.gsio.kkt.server

import org.gsio.kkt.runtime.KInferConfig
import org.gsio.kkt.runtime.KInferRuntime
import org.gsio.kkt.runtime.Meter
import org.gsio.kkt.runtime.PreferredBackend
import org.gsio.kkt.runtime.TritonMetalService

/** Test helper: echo-only runtime without Metal load. */
internal fun echoRuntime(meter: Meter = Meter.None): KInferRuntime =
    KInferRuntime.start(
        config = KInferConfig(backend = PreferredBackend.Echo),
        meter = meter,
        startMetalAsync = false,
    )

/** Test helper: wrap a preloaded Metal service. */
internal fun metalRuntime(
    triton: TritonMetalService,
    meter: Meter = Meter.None,
): KInferRuntime =
    KInferRuntime.start(
        config =
            KInferConfig(
                backend = PreferredBackend.Auto,
                modelName = triton.modelName,
                modelRepositoryPath = triton.repositoryPath,
            ),
        meter = meter,
        initialTritonMetal = triton,
        startMetalAsync = false,
    )
