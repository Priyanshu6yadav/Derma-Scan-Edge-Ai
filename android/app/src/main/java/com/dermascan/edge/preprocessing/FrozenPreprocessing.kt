package com.dermascan.edge.preprocessing

import com.dermascan.edge.domain.DeploymentConfig
import kotlin.math.abs
import kotlin.math.max

/** Unpremultiplied RGB pixels; orientation is deliberately unchanged, matching frozen Python. */
data class RgbImage(val width: Int, val height: Int, val pixels: IntArray) {
    init {
        require(width > 0 && height > 0) { "Image dimensions must be positive" }
        require(width.toLong() * height == pixels.size.toLong()) { "RGB buffer length mismatch" }
    }
}

/**
 * Pillow 13.0.0 ImageOps.pad(BILINEAR) on RGB8 followed by ToTensor and Normalize.
 * Uses Pillow's separable, antialiased 22-bit coefficient algorithm, including its
 * vertical-first optimization. Bitmap.createScaledBitmap does not provide these semantics.
 * Algorithm references: Pillow 13.0.0 ImageOps.py and libImaging/Resample.c (MIT-CMU license).
 * https://github.com/python-pillow/Pillow/tree/13.0.0/src/libImaging
 */
object FrozenPreprocessing {
    fun tensor(image: RgbImage, config: DeploymentConfig): FloatArray = tensor(
        image, config.imageSize, config.mean, config.std, config.paddingColor, config.pixelScale
    )

    fun tensor(
        image: RgbImage,
        size: Int,
        mean: FloatArray,
        std: FloatArray,
        padding: IntArray,
        pixelScale: Float = 255f
    ): FloatArray {
        require(size in 1..4096 && mean.size == 3 && std.size == 3 && padding.size == 3)
        require(pixelScale > 0f && std.all { it > 0f })
        val padded = pad(image, size, padding)
        val plane = size * size
        val output = FloatArray(plane * 3)
        for (index in padded.pixels.indices) {
            val pixel = padded.pixels[index]
            // Separate float operations mirror torchvision ToTensor + Normalize (no fused operations).
            output[index] = (((pixel ushr 16) and 255).toFloat() / pixelScale - mean[0]) / std[0]
            output[plane + index] = (((pixel ushr 8) and 255).toFloat() / pixelScale - mean[1]) / std[1]
            output[2 * plane + index] = ((pixel and 255).toFloat() / pixelScale - mean[2]) / std[2]
        }
        return output
    }

    fun pad(image: RgbImage, size: Int, padding: IntArray): RgbImage {
        require(size > 0 && size <= 4096 && padding.size == 3 && padding.all { it in 0..255 })
        var width = size
        var height = size
        val ratio = image.width.toDouble() / image.height
        if (ratio > 1.0) height = pythonRound(image.height.toDouble() / image.width * size)
        else if (ratio < 1.0) width = pythonRound(image.width.toDouble() / image.height * size)
        val fill = (padding[0] shl 16) or (padding[1] shl 8) or padding[2]
        val pixels = IntArray(size * size) { fill }
        // Pillow 13 permits zero contained width/height for extremely thin images; pad stays solid.
        if (width == 0 || height == 0) return RgbImage(size, size, pixels)
        val resized = resize(image, width, height)
        val left = pythonRound((size - width) * 0.5)
        val top = pythonRound((size - height) * 0.5)
        for (y in 0 until height) resized.pixels.copyInto(pixels, (top + y) * size + left, y * width, (y + 1) * width)
        return RgbImage(size, size, pixels)
    }

    /** Bilinear resize with downsampling support expansion, per Pillow RGB uint8 path. */
    fun resize(image: RgbImage, width: Int, height: Int): RgbImage {
        require(width > 0 && height > 0 && width.toLong() * height <= Int.MAX_VALUE)
        if (width == image.width && height == image.height) return image
        val horizontalFirst = !((image.height - height) > 0 &&
            (image.height - height).toLong() > (image.width - width).toLong() * 2)
        return if (horizontalFirst) vertical(horizontal(image, width), height)
        else horizontal(vertical(image, height), width)
    }

    // Python round uses ties-to-even, unlike kotlin.math.roundToInt.
    internal fun pythonRound(value: Double): Int = Math.rint(value).toInt()

    private data class Coefficients(val start: Int, val weights: IntArray)
    private fun coefficients(input: Int, output: Int): Array<Coefficients> {
        val scale = input.toDouble() / output
        val filterScale = max(1.0, scale)
        val inverse = 1.0 / filterScale
        return Array(output) { index ->
            val center = (index + 0.5) * scale
            val start = (center - filterScale + 0.5).toInt().coerceAtLeast(0)
            val end = (center + filterScale + 0.5).toInt().coerceAtMost(input)
            val weights = DoubleArray(end - start) { offset ->
                val distance = abs((offset + start - center + 0.5) * inverse)
                if (distance < 1.0) 1.0 - distance else 0.0
            }
            val total = weights.sum()
            Coefficients(start, IntArray(weights.size) { offset ->
                (0.5 + weights[offset] / total * (1 shl 22)).toInt()
            })
        }
    }

    private fun horizontal(image: RgbImage, width: Int): RgbImage {
        if (width == image.width) return image
        val coefficients = coefficients(image.width, width)
        val result = IntArray(width * image.height)
        for (y in 0 until image.height) for (x in 0 until width) {
            val coefficient = coefficients[x]
            var red = 1 shl 21
            var green = 1 shl 21
            var blue = 1 shl 21
            for (k in coefficient.weights.indices) {
                val pixel = image.pixels[y * image.width + coefficient.start + k]
                val weight = coefficient.weights[k]
                red += ((pixel ushr 16) and 255) * weight
                green += ((pixel ushr 8) and 255) * weight
                blue += (pixel and 255) * weight
            }
            result[y * width + x] = ((red shr 22).coerceIn(0, 255) shl 16) or
                ((green shr 22).coerceIn(0, 255) shl 8) or (blue shr 22).coerceIn(0, 255)
        }
        return RgbImage(width, image.height, result)
    }

    private fun vertical(image: RgbImage, height: Int): RgbImage {
        if (height == image.height) return image
        val coefficients = coefficients(image.height, height)
        val result = IntArray(image.width * height)
        for (y in 0 until height) for (x in 0 until image.width) {
            val coefficient = coefficients[y]
            var red = 1 shl 21
            var green = 1 shl 21
            var blue = 1 shl 21
            for (k in coefficient.weights.indices) {
                val pixel = image.pixels[(coefficient.start + k) * image.width + x]
                val weight = coefficient.weights[k]
                red += ((pixel ushr 16) and 255) * weight
                green += ((pixel ushr 8) and 255) * weight
                blue += (pixel and 255) * weight
            }
            result[y * image.width + x] = ((red shr 22).coerceIn(0, 255) shl 16) or
                ((green shr 22).coerceIn(0, 255) shl 8) or (blue shr 22).coerceIn(0, 255)
        }
        return RgbImage(image.width, height, result)
    }
}
