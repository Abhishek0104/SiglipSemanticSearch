package com.example.siglipsemanticsearch

import android.content.Context
import android.graphics.Bitmap
import android.util.Log
import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import java.io.File
import java.io.FileOutputStream
import java.nio.FloatBuffer
import java.util.Collections

class SiglipVisionEncoder(
    private val context: Context,
    private val modelName: String = "siglip_vision_quant.ort" // Use .ort file
) {
    private var env: OrtEnvironment? = null
    private var session: OrtSession? = null
    private val imageProcessor = SiglipImageProcessor()

    companion object {
        private const val TAG = "SiglipVisionEncoder"
        private const val IMAGE_SIZE = 384
    }

    init {
        setup()
    }

    private fun setup() {
        try {
            env = OrtEnvironment.getEnvironment()

            val modelFile = assetToFile(modelName)
            Log.d(TAG, "Loading ONNX Model: ${modelFile.absolutePath}")

            val sessionOptions = OrtSession.SessionOptions()
            session = env?.createSession(modelFile.absolutePath, sessionOptions)

            Log.d(TAG, "SiglipVisionEncoder (ONNX) loaded successfully!")

        } catch (e: Exception) {
            Log.e(TAG, "Error loading vision model", e)
            throw RuntimeException("Failed to initialize SiglipVisionEncoder", e)
        }
    }

    fun encode(bitmap: Bitmap): FloatArray {
        val loadedSession = session ?: throw IllegalStateException("Model not loaded")
        val loadedEnv = env ?: throw IllegalStateException("Environment not loaded")

        val startTime = System.currentTimeMillis()

        // 1. Preprocess: Bitmap -> FloatArray (CHW, Normalized)
        val inputData = imageProcessor.process(bitmap)

        // 2. Create Tensor
        // Shape: [1, 3, 384, 384]
        val shape = longArrayOf(1, 3, IMAGE_SIZE.toLong(), IMAGE_SIZE.toLong())
        val floatBuffer = FloatBuffer.wrap(inputData)

        val inputTensor = OnnxTensor.createTensor(loadedEnv, floatBuffer, shape)

        // 3. Run Inference
        // Input name is usually "input_image" based on your export script
        val inputs = Collections.singletonMap("input_image", inputTensor)

        val results = loadedSession.run(inputs)

        // 4. Extract Output
        // Usually "image_embedding" or output 0
        val outputTensor = results[0] as OnnxTensor
        val outputFloatBuffer = outputTensor.floatBuffer

        val embedding = FloatArray(outputFloatBuffer.remaining())
        outputFloatBuffer.get(embedding)

        // Cleanup
        inputTensor.close()
        results.close()

        val duration = System.currentTimeMillis() - startTime
        Log.d(TAG, "Vision Inference (ONNX) finished in ${duration}ms. Embedding size: ${embedding.size}")

        return embedding
    }

    fun destroy() {
        session?.close()
        env?.close()
        session = null
        env = null
    }

    private fun assetToFile(assetName: String): File {
        val file = File(context.filesDir, assetName)
        if (!file.exists()) {
            Log.d(TAG, "Copying $assetName from assets...")
            context.assets.open(assetName).use { inputStream ->
                FileOutputStream(file).use { outputStream ->
                    inputStream.copyTo(outputStream)
                }
            }
        }
        return file
    }
}