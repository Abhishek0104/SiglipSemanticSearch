package com.example.siglipsemanticsearch

import kotlin.math.sqrt

fun calculateCosineSimilarity(vecA: FloatArray, vecB: FloatArray): Float {
    if (vecA.size != vecB.size) return 0f

    var dotProduct = 0.0f
    var normA = 0.0f
    var normB = 0.0f

    for (i in vecA.indices) {
        dotProduct += vecA[i] * vecB[i]
        normA += vecA[i] * vecA[i]
        normB += vecB[i] * vecB[i]
    }

    return if (normA > 0 && normB > 0) {
        dotProduct / (sqrt(normA) * sqrt(normB))
    } else {
        0f
    }
}