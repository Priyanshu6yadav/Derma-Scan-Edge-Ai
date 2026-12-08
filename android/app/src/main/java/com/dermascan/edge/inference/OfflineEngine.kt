package com.dermascan.edge.inference

import android.content.res.AssetManager
import ai.onnxruntime.*
import com.dermascan.edge.domain.DeploymentConfig
import java.io.Closeable
import java.nio.FloatBuffer
import java.security.MessageDigest

/** Owns one CPU session; all tensor/result native handles are closed on each call. */
class OfflineEngine(assets: AssetManager, val threads: Int = 2) : Closeable {
    private val configBytes = assets.open("deployment_config.json").use { it.readBytes() }
    val config: DeploymentConfig
    init {
        val configSha = MessageDigest.getInstance("SHA-256").digest(configBytes).joinToString("") { "%02x".format(it) }
        require(configSha == "9fefed5228159e1c9a5469a1f21604d90ef97da65907ae41d67aa4498917d9a1") { "Frozen configuration checksum verification failed" }
        config = DeploymentConfig.parse(configBytes.toString(Charsets.UTF_8))
    }
    private val environment = OrtEnvironment.getEnvironment()
    private val session: OrtSession
    val runtimeVersion: String get() = environment.version
    init {
        environment.setTelemetry(false)
        val bytes = assets.open(config.modelFilename).use { it.readBytes() }
        val digest = MessageDigest.getInstance("SHA-256").digest(bytes).joinToString("") { "%02x".format(it) }
        require(digest == config.sha256) { "Model checksum verification failed" }
        session = OrtSession.SessionOptions().use { options ->
            options.setIntraOpNumThreads(threads)
            options.setInterOpNumThreads(1)
            options.setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
            environment.createSession(bytes, options)
        }
        try {
            val input = session.inputInfo[config.inputName]?.info as? TensorInfo
            val output = session.outputInfo[config.outputName]?.info as? TensorInfo
            require(input != null && input.type == OnnxJavaType.FLOAT && input.shape.contentEquals(longArrayOf(1, 3, 224, 224))) { "Unexpected ONNX input" }
            require(output != null && output.type == OnnxJavaType.FLOAT && output.shape.contentEquals(longArrayOf(1, 6))) { "Unexpected ONNX output" }
        } catch (failure: Exception) { session.close(); throw failure }
    }
    @Synchronized fun predict(input: FloatArray): FloatArray {
        require(input.size == 3 * config.imageSize * config.imageSize && input.all { it.isFinite() }) { "Expected finite NCHW Float32 input" }
        OnnxTensor.createTensor(environment, FloatBuffer.wrap(input), longArrayOf(1, 3, config.imageSize.toLong(), config.imageSize.toLong())).use { tensor ->
            session.run(mapOf(config.inputName to tensor), setOf(config.outputName)).use { outputs ->
                @Suppress("UNCHECKED_CAST")
                val values = outputs[0].value as Array<FloatArray>
                return values.single().copyOf()
            }
        }
    }
    @Synchronized override fun close() { session.close() }
}
