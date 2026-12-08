package com.dermascan.edge.data

import android.net.Uri
import android.graphics.Bitmap
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import org.junit.Assert.*
import org.junit.Test
import org.junit.runner.RunWith
import java.io.File

/** Tests the real ContentResolver decode route, not just a stand-alone BitmapFactory call. */
@RunWith(AndroidJUnit4::class)
class ImageDecoderInstrumentationTest {
    @Test fun transparentImageIsRejectedExplicitly() {
        val target = InstrumentationRegistry.getInstrumentation().targetContext
        val file = File.createTempFile("transparent-fixture-", ".png", target.cacheDir)
        val bitmap = Bitmap.createBitmap(3, 3, Bitmap.Config.ARGB_8888)
        try {
            bitmap.eraseColor(0x00808080)
            file.outputStream().use { bitmap.compress(Bitmap.CompressFormat.PNG, 100, it) }
            try {
                ImageDecoder.decode(target.contentResolver, Uri.fromFile(file))
                fail("Transparent input unexpectedly accepted")
            } catch (expected: IllegalArgumentException) {
                assertTrue(expected.message?.contains("Transparent", ignoreCase = true) == true)
            }
        } finally { bitmap.recycle(); file.delete() }
    }

    @Test fun corruptImageIsRejectedExplicitly() {
        val target = InstrumentationRegistry.getInstrumentation().targetContext
        val file = File.createTempFile("corrupt-fixture-", ".jpg", target.cacheDir)
        try {
            file.writeText("not an encoded image")
            try {
                ImageDecoder.decode(target.contentResolver, Uri.fromFile(file))
                fail("Corrupt input unexpectedly decoded")
            } catch (expected: IllegalArgumentException) {
                assertTrue(expected.message?.contains("corrupt", ignoreCase = true) == true)
            }
        } finally { file.delete() }
    }
}
