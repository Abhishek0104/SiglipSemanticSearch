package com.example.siglipsemanticsearch

import android.content.Context
import android.util.Log
import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession // Ensure this import matches your package
import java.io.File
import java.io.FileOutputStream
import java.nio.LongBuffer
import java.util.Collections

/**
 * Wraps the Text Model (ONNX) and uses ClipTokenizer.
 */
class SiglipTextEncoder(
    private val context: Context,
    private val modelName: String = "siglip_text_quant.ort"
) {
    private var env: OrtEnvironment? = null
    private var session: OrtSession? = null

    // CHANGED: Switch to ClipTokenizer
    private var tokenizer: ClipTokenizer? = null

    companion object {
        private const val TAG = "SiglipTextEncoder"

        // CHANGED: CLIP standard context length is 77.
        // SigLIP default is often 64. Ensure your ONNX model expects 77.
        private const val SEQUENCE_LENGTH = 64
    }

    init {
        setup()
    }

    private fun setup() {
        try {
            // 1. Initialize ORT Environment
            env = OrtEnvironment.getEnvironment()

            // 2. Load Model
            val modelFile = assetToFile(modelName)
            Log.d(TAG, "Loading ONNX Model: ${modelFile.absolutePath}")

            val sessionOptions = OrtSession.SessionOptions()
            // sessionOptions.setIntraOpNumThreads(2) // Optional optimization

            session = env?.createSession(modelFile.absolutePath, sessionOptions)

            // 3. Setup Tokenizer
            // CHANGED: ClipTokenizer loads its own asset (bpe_simple_vocab_16e6.txt) internally.
            // We no longer need to pass a tokenizer.json file here.
            tokenizer = ClipTokenizer(context)

            Log.d(TAG, "SiglipTextEncoder (with ClipTokenizer) initialized successfully!")

        } catch (e: Exception) {
            Log.e(TAG, "Failed to initialize SiglipTextEncoder", e)
            throw RuntimeException("Initialization failed", e)
        }
    }

    fun encode(text: String): FloatArray {
        val loadedSession = session ?: throw IllegalStateException("Session not loaded")
        val loadedTokenizer = tokenizer ?: throw IllegalStateException("Tokenizer not loaded")
        val loadedEnv = env ?: throw IllegalStateException("Environment not loaded")

        val startTime = System.currentTimeMillis()

        // 1. Tokenize -> List<Int>
        // ClipTokenizer returns a List<Int> padded to 77 automatically
        val tokenIdsList = loadedTokenizer.tokenize(text)

        // 2. Create Input Tensor (ONNX expects Long/Int64)
        // Shape: [1, Sequence Length]
        val shape = longArrayOf(1, SEQUENCE_LENGTH.toLong())

        // Safety check: ensure tokenizer output matches the ONNX input shape
        val finalTokenIds = if (tokenIdsList.size != SEQUENCE_LENGTH) {
            Log.w(TAG, "Tokenizer output size (${tokenIdsList.size}) != Model expectation ($SEQUENCE_LENGTH). Truncating/Padding.")
            // Basic adjustment if mismatch occurs
            if (tokenIdsList.size > SEQUENCE_LENGTH) {
                tokenIdsList.take(SEQUENCE_LENGTH)
            } else {
                tokenIdsList + List(SEQUENCE_LENGTH - tokenIdsList.size) { 0 } // Pad with 0 (check if EOT is preferred)
            }
        } else {
            tokenIdsList
        }

        // Convert List<Int> to LongArray for ONNX
        val tokenIdsLong = finalTokenIds.map { it.toLong() }.toLongArray()
        val longBuffer = LongBuffer.wrap(tokenIdsLong)

        val inputTensor = OnnxTensor.createTensor(loadedEnv, longBuffer, shape)

        // 3. Run Inference
        // Check input name: Standard CLIP/SigLIP ONNX usually uses "input_ids"
        val inputs = Collections.singletonMap("input_ids", inputTensor)

        val results = loadedSession.run(inputs)

        // 4. Extract Output
        // Usually "text_embedding" or "output" (index 0)
        val outputTensor = results[0] as OnnxTensor
        val floatBuffer = outputTensor.floatBuffer

        val embedding = FloatArray(floatBuffer.remaining())
        floatBuffer.get(embedding)

        // Cleanup
        inputTensor.close()
        results.close()

        val duration = System.currentTimeMillis() - startTime
        Log.d(TAG, "Text Inference (ONNX) finished in ${duration}ms. Embedding size: ${embedding.size}")

        return embedding
    }

    fun destroy() {
        session?.close()
        env?.close()
        session = null
        env = null
        // Tokenizer is just a class, GC handles it
        tokenizer = null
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