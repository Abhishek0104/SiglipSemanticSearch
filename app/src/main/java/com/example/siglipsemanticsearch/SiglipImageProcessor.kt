package com.example.siglipsemanticsearch

import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Matrix
import android.graphics.Paint
import java.nio.FloatBuffer

/**
 * Preprocessing pipeline for SigLIP2 Vision Encoder.
 * * Pipeline:
 * 1. Resize (smaller edge -> 384, bicubic interpolation)
 * 2. CenterCrop (384x384)
 * 3. ToTensor (0-255 -> 0.0-1.0, HWC -> CHW)
 * 4. Normalize (Specific SigLIP mean/std)
 */
class SiglipImageProcessor {

    companion object {
        // Target Input Size
        private const val TARGET_SIZE = 384

        // SigLIP2 Normalization Constants
        private val MEAN = floatArrayOf(0.48145466f, 0.4578275f, 0.40821073f) // R, G, B
        private val STD = floatArrayOf(0.26862954f, 0.26130258f, 0.27577711f)  // R, G, B
    }

    /**
     * Main entry point. Takes a raw Android Bitmap and returns a flattened Float array
     * representing a (1, 3, 384, 384) tensor ready for inference.
     */
    fun process(inputBitmap: Bitmap): FloatArray {
        // 1. Resize & Center Crop
        val croppedBitmap = resizeAndCenterCrop(inputBitmap, TARGET_SIZE)

        // 2. Convert to Tensor (Normalize & CHW Layout)
        return bitmapToFloatArray(croppedBitmap)
    }

    /**
     * Resizes the image so the smaller edge is TARGET_SIZE, then crops the center.
     * This matches PyTorch's Resize(size=384) + CenterCrop(size=(384,384)).
     */
    private fun resizeAndCenterCrop(bitmap: Bitmap, targetSize: Int): Bitmap {
        val w = bitmap.width
        val h = bitmap.height

        // Calculate scale to make the smaller dimension equal to targetSize
        val scale = if (w < h) {
            targetSize.toFloat() / w
        } else {
            targetSize.toFloat() / h
        }

        val newW = (w * scale).toInt()
        val newH = (h * scale).toInt()

        // Create the scaled bitmap
        // Note: Android uses Bilinear by default. For strict Bicubic, you'd need custom libs,
        // but Bilinear is standard for mobile inference and usually sufficient.
        val scaledBitmap = Bitmap.createScaledBitmap(bitmap, newW, newH, true)

        // Calculate crop offsets to center the crop
        val dx = (newW - targetSize) / 2
        val dy = (newH - targetSize) / 2

        // Create the final cropped 384x384 bitmap
        return Bitmap.createBitmap(scaledBitmap, dx, dy, targetSize, targetSize)
    }

    /**
     * Converts Bitmap pixels to a normalized FloatArray in CHW (Channel-Height-Width) format.
     */
    private fun bitmapToFloatArray(bitmap: Bitmap): FloatArray {
        val width = bitmap.width
        val height = bitmap.height
        val size = width * height

        // Output buffer: 3 channels * width * height
        val floatArray = FloatArray(3 * size)

        // Int array to hold raw pixel values
        val intValues = IntArray(size)
        bitmap.getPixels(intValues, 0, width, 0, 0, width, height)

        // Loop through all pixels
        for (i in 0 until size) {
            val pixelValue = intValues[i]

            // Extract RGB components (0-255)
            // Android colors are ARGB (bits 24-31 are Alpha, 16-23 Red, 8-15 Green, 0-7 Blue)
            val r = (pixelValue shr 16) and 0xFF
            val g = (pixelValue shr 8) and 0xFF
            val b = pixelValue and 0xFF

            // Normalize: (Pixel/255.0 - Mean) / Std
            // We store them in Planar format (CHW):
            // All Reds first, then all Greens, then all Blues.

            // R Channel index: i
            floatArray[i] = ((r / 255.0f) - MEAN[0]) / STD[0]

            // G Channel index: i + size
            floatArray[i + size] = ((g / 255.0f) - MEAN[1]) / STD[1]

            // B Channel index: i + size * 2
            floatArray[i + size * 2] = ((b / 255.0f) - MEAN[2]) / STD[2]
        }

        return floatArray
    }
}