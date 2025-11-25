package com.example.siglipsemanticsearch

import android.util.JsonReader
import android.util.JsonToken
import java.io.File
import java.io.FileReader
import java.text.Normalizer

class SiglipTokenizer(
    private val vocab: Map<String, Int>,
    private val merges: Map<String, Int>,
    private val specialTokens: Map<String, Int>
) {
    private val bpeCache = mutableMapOf<String, List<String>>()

    companion object {
        private const val UNK_TOKEN = "<unk>"
        private const val BOS_TOKEN = "<bos>"
        private const val EOS_TOKEN = "<eos>"
        private const val PAD_TOKEN = "<pad>"
        private const val SPIECE_UNDERLINE = "\u2581"
        private const val CONTEXT_LENGTH = 64 // SigLIP default (unlike CLIP's 77)

        fun create(jsonFile: File): SiglipTokenizer {
            return FileReader(jsonFile).use { reader ->
                parseJsonStream(JsonReader(reader))
            }
        }

        private fun parseJsonStream(reader: JsonReader): SiglipTokenizer {
            // SigLIP vocab is huge (~250k), pre-allocate to avoid OOM resizing
            val vocabMap = HashMap<String, Int>(260000)
            val mergesMap = HashMap<String, Int>(260000)
            val specialTokensMap = HashMap<String, Int>()

            reader.beginObject()
            while (reader.hasNext()) {
                val name = reader.nextName()
                if (name == "model") {
                    parseModelObject(reader, vocabMap, mergesMap)
                } else if (name == "added_tokens") {
                    parseAddedTokens(reader, specialTokensMap)
                } else {
                    reader.skipValue()
                }
            }
            reader.endObject()
            return SiglipTokenizer(vocabMap, mergesMap, specialTokensMap)
        }

        private fun parseModelObject(
            reader: JsonReader,
            vocabMap: HashMap<String, Int>,
            mergesMap: HashMap<String, Int>
        ) {
            reader.beginObject()
            while (reader.hasNext()) {
                val name = reader.nextName()
                when (name) {
                    "vocab" -> {
                        reader.beginObject()
                        while (reader.hasNext()) {
                            val key = reader.nextName()
                            val value = reader.nextInt()
                            vocabMap[key] = value
                        }
                        reader.endObject()
                    }
                    "merges" -> {
                        reader.beginArray()
                        var rank = 0
                        while (reader.hasNext()) {
                            if (reader.peek() == JsonToken.BEGIN_ARRAY) {
                                // Format: [["a", "b"], ...]
                                reader.beginArray()
                                val p1 = reader.nextString()
                                val p2 = reader.nextString()
                                reader.endArray()
                                mergesMap["$p1 $p2"] = rank
                            } else {
                                // Format: ["a b", ...]
                                val mergeStr = reader.nextString()
                                mergesMap[mergeStr] = rank
                            }
                            rank++
                        }
                        reader.endArray()
                    }
                    else -> reader.skipValue()
                }
            }
            reader.endObject()
        }

        private fun parseAddedTokens(reader: JsonReader, specialTokensMap: HashMap<String, Int>) {
            reader.beginArray()
            while (reader.hasNext()) {
                reader.beginObject()
                var content = ""
                var id = -1
                while (reader.hasNext()) {
                    val name = reader.nextName()
                    when (name) {
                        "content" -> content = reader.nextString()
                        "id" -> id = reader.nextInt()
                        else -> reader.skipValue()
                    }
                }
                reader.endObject()
                if (content.isNotEmpty() && id != -1) {
                    specialTokensMap[content] = id
                }
            }
            reader.endArray()
        }
    }

    fun tokenize(text: String): IntArray {
        val tokens = mutableListOf<Int>()

        // 1. Normalization
        var cleaned = Normalizer.normalize(text, Normalizer.Form.NFKC)

        // 2. Replace spaces with Underscore
        // NOTE: We do NOT force a leading underscore here.
        // This matches Python where "a" (start) is different from " a" (middle).
        cleaned = cleaned.replace(" ", SPIECE_UNDERLINE)

        // 3. BPE
        val bpeTokens = bpe(cleaned)

        // 4. Map to IDs
        for (token in bpeTokens) {
            val id = vocab[token] ?: specialTokens[token] ?: vocab[UNK_TOKEN] ?: 3
            tokens.add(id)
        }

        // 5. Add EOS (End of Sentence)
        tokens.add(vocab[EOS_TOKEN] ?: specialTokens[EOS_TOKEN] ?: 1)

        // 6. Padding (Fill with 0s up to CONTEXT_LENGTH)
        val padId = vocab[PAD_TOKEN] ?: specialTokens[PAD_TOKEN] ?: 0
        while (tokens.size < CONTEXT_LENGTH) {
            tokens.add(padId)
        }

        // 7. Truncate if too long
        if (tokens.size > CONTEXT_LENGTH) {
            // Keep the last token as EOS if we truncate?
            // Usually better to just hard truncate for simplicity or keep EOS.
            // Simple truncation:
            return tokens.subList(0, CONTEXT_LENGTH).toIntArray()
        }

        return tokens.toIntArray()
    }

    private fun bpe(token: String): List<String> {
        if (bpeCache.containsKey(token)) return bpeCache[token]!!

        var word = token.toCharArray().map { it.toString() }.toMutableList()

        if (word.size <= 1) return word

        while (word.size > 1) {
            var minRank = Int.MAX_VALUE
            var bestPairIdx = -1
            var bestPairStr = ""

            for (i in 0 until word.size - 1) {
                val pair = "${word[i]} ${word[i + 1]}"
                val rank = merges[pair]

                if (rank != null && rank < minRank) {
                    minRank = rank
                    bestPairIdx = i
                    bestPairStr = word[i] + word[i + 1]
                }
            }

            if (bestPairIdx == -1) break

            val newWord = mutableListOf<String>()
            var i = 0
            while (i < word.size) {
                if (i == bestPairIdx) {
                    newWord.add(bestPairStr)
                    i += 2
                } else {
                    newWord.add(word[i])
                    i++
                }
            }
            word = newWord
        }

        bpeCache[token] = word
        return word
    }
}