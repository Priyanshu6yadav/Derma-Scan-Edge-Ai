package com.dermascan.edge.domain

import org.json.JSONObject

data class DeploymentConfig(
    val modelFilename: String, val sha256: String, val version: String,
    val inputName: String, val outputName: String,
    val classNames: List<String>, val malignantClassIds: IntArray,
    val imageSize: Int, val mean: FloatArray, val std: FloatArray,
    val paddingColor: IntArray, val pixelScale: Float,
    val threshold: Double, val temperature: Double,
    val minSharpness: Double, val maxDarkFraction: Double, val maxBrightFraction: Double,
) {
    companion object {
        fun parse(text: String): DeploymentConfig {
            val root = JSONObject(text)
            val pre = root.getJSONObject("preprocessing")
            val quality = root.getJSONObject("quality_gate")
            val decision = root.getJSONObject("decision")
            fun strings(key: String) = root.getJSONArray(key).let { a -> List(a.length()) { a.getString(it) } }
            fun ints(json: JSONObject, key: String) = json.getJSONArray(key).let { a -> IntArray(a.length()) { a.getInt(it) } }
            fun floats(key: String) = pre.getJSONArray(key).let { a -> FloatArray(a.length()) { a.getDouble(it).toFloat() } }
            val config = DeploymentConfig(
                root.getString("model_filename"), root.getString("sha256"), root.getString("version"),
                root.getString("input_name"), root.getString("output_name"), strings("class_names"),
                ints(root, "malignant_class_ids"), pre.getInt("size"), floats("mean"), floats("std"),
                ints(pre, "padding_color"), pre.getDouble("pixel_scale").toFloat(),
                decision.getDouble("malignancy_threshold"), decision.getDouble("temperature"),
                quality.getDouble("min_sharpness"), quality.getDouble("max_dark_fraction"), quality.getDouble("max_bright_fraction"))
            require(config.classNames == listOf("ACK", "BCC", "MEL", "NEV", "SCC", "SEK")) { "Unexpected frozen class order" }
            require(config.malignantClassIds.contentEquals(intArrayOf(1, 2, 4))) { "Unexpected malignant classes" }
            require(ints(root, "input_shape").contentEquals(intArrayOf(1, 3, 224, 224))) { "Unexpected input shape" }
            require(config.imageSize == 224 && root.getString("input_dtype") == "float32" && pre.getString("layout") == "NCHW")
            require(config.mean.size == 3 && config.std.size == 3 && config.paddingColor.size == 3)
            require(config.std.all { it > 0f } && config.temperature > 0 && config.threshold in 0.0..1.0)
            require(config.sha256 == "6b1e6b5b1bf0fa65f1afbb458393941f00152bdfa55cdf212eece2608f508e50") { "Unapproved frozen model checksum" }
            require(config.modelFilename == "dermascan_mixed.onnx") { "Unapproved prediction artifact" }
            require(!decision.getBoolean("confidence_rejection_enabled") && !decision.getBoolean("ood_detection_validated"))
            require(root.getBoolean("research_only") && !root.getBoolean("clinical_validation_completed"))
            require(quality.getBoolean("enabled"))
            return config
        }
    }
}
