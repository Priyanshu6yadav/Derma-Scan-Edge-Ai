import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.abs
import com.dermascan.edge.preprocessing.*
import com.dermascan.edge.quality.FrozenQuality
fun main(args:Array<String>) {
    val size=args[1].toInt()
    val mean=args[2].split(',').map { it.toFloat() }.toFloatArray()
    val std=args[3].split(',').map { it.toFloat() }.toFloatArray()
    val padding=args[4].split(',').map { it.toInt() }.toIntArray()
    val pixelScale=args[5].toFloat()
    for(line in File(args[0]).readLines()) {
        val row=line.split('\t');val id=row[0];val w=row[1].toInt();val h=row[2].toInt()
        val rgb=File(row[3]).readBytes()
        val image=RgbImage(w,h,IntArray(w*h) { i -> ((rgb[i*3].toInt() and 255) shl 16) or
            ((rgb[i*3+1].toInt() and 255) shl 8) or (rgb[i*3+2].toInt() and 255) })
        val expected=ByteBuffer.wrap(File(row[4]).readBytes()).order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer()
        val actual=FrozenPreprocessing.tensor(image,size,mean,std,padding,pixelScale)
        var max=0f;var differing=0
        actual.forEachIndexed { i,v -> val difference=abs(v-expected.get(i));if(difference>max)max=difference;if(difference>0f)differing++ }
        val quality=FrozenQuality.measure(image)
        println("$id\t$max\t$differing\t${quality.sharpness}\t${quality.brightness}\t${quality.darkFraction}\t${quality.brightFraction}")
    }
}
