package com.dermascan.edge.data

import android.content.ContentResolver
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.net.Uri
import com.dermascan.edge.preprocessing.RgbImage
import java.io.ByteArrayOutputStream

object ImageDecoder {
    data class Decoded(val bitmap: Bitmap, val rgb: RgbImage)
    /** Frozen Python source ignores EXIF. Do not silently rotate pixels here. */
    fun decode(resolver: ContentResolver, uri: Uri): Decoded {
        val encoded = requireNotNull(resolver.openInputStream(uri)) { "Unable to read image" }.use { stream ->
            val buffer = ByteArray(16 * 1024)
            val output = ByteArrayOutputStream()
            while (true) {
                val count = stream.read(buffer)
                if (count < 0) break
                require(output.size().toLong()+count <= 32L*1024*1024) { "Encoded image exceeds 32 MB limit" }
                output.write(buffer,0,count)
            }
            FrozenImageBytes.ignorePngColorMetadata(output.toByteArray())
        }
        val bounds = BitmapFactory.Options().apply { inJustDecodeBounds = true }
        BitmapFactory.decodeByteArray(encoded,0,encoded.size,bounds)
        require(bounds.outWidth > 0 && bounds.outHeight > 0) { "Unsupported or corrupt image" }
        val pixelLimit = minOf(24_000_000L, Runtime.getRuntime().maxMemory() / 24)
        val budgetMp = String.format(java.util.Locale.US, "%.1f", pixelLimit / 1_000_000.0)
        require(bounds.outWidth.toLong() * bounds.outHeight <= pixelLimit) {
            "Image exceeds this device's decoding memory budget ($budgetMp megapixels). Select a smaller image; this prototype does not silently change preprocessing."
        }
        val options = BitmapFactory.Options().apply {
            inPreferredConfig = Bitmap.Config.ARGB_8888
            inScaled = false
            inPremultiplied = false
        }
        val bitmap = BitmapFactory.decodeByteArray(encoded,0,encoded.size,options)
            ?: error("Unable to decode image")
        try {
            require(bitmap.colorSpace?.isSrgb != false) { "Wide-gamut input is unverified. Select an sRGB image." }
            val pixels = IntArray(bitmap.width * bitmap.height)
            bitmap.getPixels(pixels, 0, bitmap.width, 0, 0, bitmap.width, bitmap.height)
            require(pixels.all { (it ushr 24) == 255 }) { "Transparent image decoding is unverified. Select an opaque RGB image." }
            for (i in pixels.indices) pixels[i] = pixels[i] and 0xffffff
            return Decoded(bitmap, RgbImage(bitmap.width, bitmap.height, pixels))
        } catch (failure: Exception) { bitmap.recycle(); throw failure }
    }
}
