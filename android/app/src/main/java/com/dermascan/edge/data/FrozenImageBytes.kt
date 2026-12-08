package com.dermascan.edge.data

import java.io.ByteArrayOutputStream

/**
 * Pillow convert("RGB") does not perform ICC/gamma color management. Android's PNG decoder
 * otherwise assigns embedded color spaces and getPixels() converts their samples to sRGB.
 * Remove only PNG color-description metadata before decode, retaining every IDAT byte and
 * critical chunk unchanged. This implements the frozen raw-sample semantics, not a new transform.
 */
object FrozenImageBytes {
    private val signature = byteArrayOf(137.toByte(),80,78,71,13,10,26,10)
    private val colorMetadata = setOf("iCCP", "gAMA", "cHRM", "sRGB", "cICP", "mDCv", "cLLi")
    fun ignorePngColorMetadata(bytes: ByteArray): ByteArray {
        if (bytes.size < 8 || !bytes.copyOfRange(0,8).contentEquals(signature)) return bytes
        val output = ByteArrayOutputStream(bytes.size)
        output.write(signature)
        var offset = 8
        var ended = false
        while (offset < bytes.size) {
            require(bytes.size-offset >= 12) { "Truncated PNG chunk" }
            val length = ((bytes[offset].toLong() and 255) shl 24) or
                ((bytes[offset+1].toLong() and 255) shl 16) or
                ((bytes[offset+2].toLong() and 255) shl 8) or (bytes[offset+3].toLong() and 255)
            require(length <= bytes.size-offset-12L) { "Invalid PNG chunk length" }
            val size = length.toInt()+12
            val type = String(bytes,offset+4,4,Charsets.US_ASCII)
            if (type !in colorMetadata) output.write(bytes,offset,size)
            offset += size
            if(type == "IEND") { ended=true;break }
        }
        require(ended) { "PNG has no end chunk" }
        return output.toByteArray()
    }
}
