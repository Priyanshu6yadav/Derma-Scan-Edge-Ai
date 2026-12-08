package com.dermascan.edge.quality

import com.dermascan.edge.domain.QualityMetrics
import com.dermascan.edge.preprocessing.FrozenPreprocessing
import com.dermascan.edge.preprocessing.RgbImage
import kotlin.math.max

object FrozenQuality {
    fun measure(image: RgbImage): QualityMetrics {
        // Frozen algorithm uses longest side 224, minimum short side 3; NO gray padding.
        val scale = 224.0 / max(image.width, image.height)
        val width = max(3, FrozenPreprocessing.pythonRound(image.width * scale))
        val height = max(3, FrozenPreprocessing.pythonRound(image.height * scale))
        val resized = FrozenPreprocessing.resize(image, width, height)
        val gray = IntArray(width * height)
        var brightness = 0L
        var dark = 0
        var bright = 0
        for (i in gray.indices) {
            val pixel = resized.pixels[i]
            // Pillow Convert.c L24: fixed-point ITU-R 601-2 luminance, rounded to uint8.
            val value = ((((pixel ushr 16) and 255) * 19595 +
                ((pixel ushr 8) and 255) * 38470 + (pixel and 255) * 7471 + 32768) shr 16)
            gray[i] = value
            brightness += value
            if (value <= 10) dark++
            if (value >= 245) bright++
        }
        // VALID 3x3 Laplacian, population variance (unbiased=False). Integer responses
        // are exact in float32; compute stable variance in double then return float32.
        var count = 0
        var mean = 0.0
        var m2 = 0.0
        for (y in 1 until height - 1) for (x in 1 until width - 1) {
            val index = y * width + x
            val value = (gray[index - width] + gray[index - 1] - 4 * gray[index] +
                gray[index + 1] + gray[index + width]).toDouble()
            count++
            val delta = value - mean
            mean += delta / count
            m2 += delta * (value - mean)
        }
        return QualityMetrics(
            (m2 / count).toFloat().toDouble(),
            (brightness.toDouble() / gray.size).toFloat().toDouble(),
            dark.toDouble() / gray.size,
            bright.toDouble() / gray.size
        )
    }
}
