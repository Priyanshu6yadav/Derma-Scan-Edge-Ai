package com.dermascan.edge.data

import org.junit.Assert.*
import org.junit.Test
import java.nio.ByteBuffer

class FrozenImageBytesTest {
    private val signature=byteArrayOf(137.toByte(),80,78,71,13,10,26,10)
    private fun chunk(type:String,data:ByteArray)=ByteBuffer.allocate(data.size+12).putInt(data.size).put(type.toByteArray(Charsets.US_ASCII)).put(data).putInt(0).array()
    @Test fun removesOnlyColorDescriptionsAndKeepsCompressedImageBytes() {
        val idat=chunk("IDAT",byteArrayOf(1,2,3,4));val end=chunk("IEND",byteArrayOf())
        val ihdr=chunk("IHDR",ByteArray(13));val text=chunk("tEXt","note".toByteArray())
        val input=signature+ihdr+chunk("gAMA",byteArrayOf(0,0,1,0))+chunk("iCCP",byteArrayOf(1,2))+text+idat+end
        assertArrayEquals(signature+ihdr+text+idat+end,FrozenImageBytes.ignorePngColorMetadata(input))
    }
    @Test fun leavesOtherFormatsUnchanged() {
        val jpeg=byteArrayOf(255.toByte(),216.toByte(),1,2,3)
        assertSame(jpeg,FrozenImageBytes.ignorePngColorMetadata(jpeg))
    }
    @Test(expected=IllegalArgumentException::class) fun rejectsTruncatedPngChunk() {
        FrozenImageBytes.ignorePngColorMetadata(signature+byteArrayOf(0,0,0,30,73,68,65,84,0,0,0,0))
    }
}
