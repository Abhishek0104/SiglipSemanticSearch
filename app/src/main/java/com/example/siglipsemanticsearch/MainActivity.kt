package com.example.siglipsemanticsearch

import android.graphics.BitmapFactory
import android.os.Bundle
import android.util.Log
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.padding
import androidx.compose.material3.Scaffold
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.ui.Modifier
import androidx.compose.ui.tooling.preview.Preview
import com.example.siglipsemanticsearch.ui.theme.SiglipSemanticSearchTheme
import java.io.File

class MainActivity : ComponentActivity() {


    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        // In your MainActivity or ViewModel
        try {
            // 1. Initialize Encoders
            val textEncoder = SiglipTextEncoder(this)
            val visionEncoder = SiglipVisionEncoder(this)


            // ... later when you have a bitmap ...
            val bitmap = BitmapFactory.decodeStream(assets.open("cat.jpg"))

// 2. Get Embeddings
            val textVector = textEncoder.encode("cat")
            Log.d("SigLIP", "Text Embedding: ${textVector.take(5)}")
            val imageVector = visionEncoder.encode(bitmap)

// 3. Compare
            val score = calculateCosineSimilarity(textVector, imageVector)
            Log.d("Search", "Match Score: $score")

        } catch (e: Exception) {
            e.printStackTrace()
        }
        enableEdgeToEdge()
        setContent {
            SiglipSemanticSearchTheme {
                Scaffold(modifier = Modifier.fillMaxSize()) { innerPadding ->
                    Greeting(
                        name = "Android",
                        modifier = Modifier.padding(innerPadding)
                    )
                }
            }
        }
    }
}

@Composable
fun Greeting(name: String, modifier: Modifier = Modifier) {
    Text(
        text = "Hello $name!",
        modifier = modifier
    )
}

@Preview(showBackground = true)
@Composable
fun GreetingPreview() {
    SiglipSemanticSearchTheme {
        Greeting("Android")
    }
}