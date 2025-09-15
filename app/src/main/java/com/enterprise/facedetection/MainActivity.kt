package com.enterprise.facedetection

import android.Manifest
import android.content.Context
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.ImageFormat
import android.graphics.Matrix
import android.graphics.Paint
import android.graphics.Rect
import android.graphics.YuvImage
import android.os.Bundle
import android.util.Log
import android.widget.Toast
import androidx.activity.ComponentActivity
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import androidx.activity.result.contract.ActivityResultContracts
import androidx.camera.core.CameraSelector
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.ImageProxy
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.compose.foundation.Image
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.Scaffold
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.LocalLifecycleOwner
import androidx.compose.ui.tooling.preview.Preview
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.core.content.ContextCompat
import com.enterprise.facedetection.ui.theme.ButtonGreen
import com.enterprise.facedetection.ui.theme.FaceDetectionTheme
import com.enterprise.facedetection.ui.theme.TextGreen
import kotlinx.coroutines.suspendCancellableCoroutine
import org.opencv.android.OpenCVLoader
import org.opencv.android.Utils
import org.opencv.core.Mat
import org.opencv.core.MatOfRect
import org.opencv.core.Scalar
import org.opencv.imgproc.Imgproc
import org.opencv.objdetect.CascadeClassifier
import java.io.ByteArrayOutputStream
import java.io.File
import java.io.FileOutputStream

class MainActivity : ComponentActivity() {

    val TAG = "MainActivity"

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        enableEdgeToEdge()

        //Before using any OpenCV function you have to load the library first.
        if (OpenCVLoader.initLocal()) {
            Log.i(TAG, "OpenCV loaded successfully");
        } else {
            Log.e(TAG, "OpenCV initialization failed!");
        }

        setContent {
            FaceDetectionTheme {

                FaceDetectionApp()

            }
        }

    }
}

@Composable
fun FaceDetectionApp() {
    Scaffold(modifier = Modifier.fillMaxSize()) { innerPadding ->
        Column(horizontalAlignment = Alignment.CenterHorizontally,
            verticalArrangement = Arrangement.Center,
            modifier = Modifier.fillMaxSize().padding(innerPadding)) {

            FaceDetectionScreen()

        }
    }
}


@Composable
fun FaceDetectionScreen() {
    val context = LocalContext.current
    val lifecycleOwner = LocalLifecycleOwner.current
    val executor = ContextCompat.getMainExecutor(context)
    val bitmapState = remember { mutableStateOf<Bitmap?>(null) }
    val permissionState = remember { mutableStateOf(false) }

    // Request camera permission on launch
    val permissionLauncher = rememberLauncherForActivityResult(
        ActivityResultContracts.RequestPermission()
    ) { isGranted ->
        permissionState.value = isGranted
    }

    LaunchedEffect(Unit) {
        permissionLauncher.launch(Manifest.permission.CAMERA)
    }

    if (!permissionState.value) {
        Text("Camera permission is required.")
        return
    }

    LaunchedEffect(Unit) {
        val cameraProvider = context.getCameraProvider()


        val imageAnalyzer =  ImageAnalysis.Builder()
            .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
            .build()

        imageAnalyzer.setAnalyzer(executor, ImageAnalysis.Analyzer { imageProxy ->

            val bitmap = imageProxy.toBitmap()
            val rotationDegrees = imageProxy.imageInfo.rotationDegrees
            val rotatedBitmap = bitmap.rotate(rotationDegrees)

            val processedBitmap = detectAndDrawFaces(context, rotatedBitmap)

            imageProxy.close()

            bitmapState.value = processedBitmap

        })


        cameraProvider.unbindAll()
        cameraProvider.bindToLifecycle(
            lifecycleOwner,
            CameraSelector.DEFAULT_FRONT_CAMERA,
            imageAnalyzer
        )
    }



    // Save Button
    Column(
        horizontalAlignment = Alignment.CenterHorizontally,
        verticalArrangement = Arrangement.SpaceBetween,
        modifier = Modifier.fillMaxSize()
    ) {

        Text("Face Detection", fontSize = 25.sp, color = TextGreen,
            modifier = Modifier.padding(25.dp))

        bitmapState.value?.let { bitmapTest ->
            Image(
                bitmap = bitmapTest.asImageBitmap(),
                contentDescription = "Processed Image",
                contentScale = ContentScale.Fit,
                modifier = Modifier.fillMaxWidth().weight(1F)
            )
        }


        Button(
            onClick = {
                bitmapState.value?.let {
                    saveBitmapToInternalStorage(context, it)
                }
            },
            colors = ButtonDefaults.buttonColors(containerColor = ButtonGreen),
            modifier = Modifier
                .padding(5.dp)
        ) {
            Text("Save Frame")
        }
    }
}

fun detectAndDrawFaces(context: Context, bitmap: Bitmap): Bitmap {
    // Load face detector
    val cascadeFile = loadCascadeFile(context, "haarcascade_frontalface_default.xml")
    val faceDetector = CascadeClassifier(cascadeFile.absolutePath)

    // Convert Bitmap to Mat (color)
    val rgbaMat = Mat()
    Utils.bitmapToMat(bitmap, rgbaMat)

    // Convert to grayscale for detection only
    val grayMat = Mat()
    Imgproc.cvtColor(rgbaMat, grayMat, Imgproc.COLOR_RGBA2GRAY)

    // Detect faces on gray image
    val faces = MatOfRect()
    faceDetector.detectMultiScale(grayMat, faces)

    // Draw rectangles on original color image
    for (rect in faces.toArray()) {
        Imgproc.rectangle(
            rgbaMat,
            rect.tl(),
            rect.br(),
            Scalar(0.0, 255.0, 0.0, 255.0), // Green rectangle
            3
        )
    }

    // Convert back to Bitmap
    val resultBitmap = Bitmap.createBitmap(rgbaMat.cols(), rgbaMat.rows(), Bitmap.Config.ARGB_8888)
    Utils.matToBitmap(rgbaMat, resultBitmap)

    return resultBitmap
}



fun loadCascadeFile(context: Context, filename: String): File {

    val cascadeDir = context.getDir("cascade", Context.MODE_PRIVATE)
    val cascadeFile = File(cascadeDir, filename)

    if(!cascadeFile.exists()){

        val inputStream = context.assets.open(filename)
        val outputStream = FileOutputStream(cascadeFile)

        val buffer = ByteArray(4096)
        var bytesRead: Int
        while (inputStream.read(buffer).also { bytesRead = it } != -1) {
            outputStream.write(buffer, 0, bytesRead)
        }

        inputStream.close()
        outputStream.close()

    }

    return cascadeFile

}



suspend fun Context.getCameraProvider(): ProcessCameraProvider =
    suspendCancellableCoroutine { cont ->
        val future = ProcessCameraProvider.getInstance(this)
        future.addListener({ cont.resume(future.get(), null) }, ContextCompat.getMainExecutor(this))
    }

fun Bitmap.rotate(degrees: Int): Bitmap {
    val matrix = Matrix().apply { postRotate(degrees.toFloat()) }
    return Bitmap.createBitmap(this, 0, 0, width, height, matrix, true)
}


fun ImageProxy.toBitmap(): Bitmap {
    val yBuffer = planes[0].buffer
    val uBuffer = planes[1].buffer
    val vBuffer = planes[2].buffer

    val ySize = yBuffer.remaining()
    val uSize = uBuffer.remaining()
    val vSize = vBuffer.remaining()

    val nv21 = ByteArray(ySize + uSize + vSize)
    yBuffer.get(nv21, 0, ySize)
    vBuffer.get(nv21, ySize, vSize)
    uBuffer.get(nv21, ySize + vSize, uSize)

    val yuvImage = YuvImage(nv21, ImageFormat.NV21, width, height, null)
    val out = ByteArrayOutputStream()
    yuvImage.compressToJpeg(Rect(0, 0, width, height), 100, out)
    val imageBytes = out.toByteArray()

    return BitmapFactory.decodeByteArray(imageBytes, 0, imageBytes.size)
}

fun saveBitmapToInternalStorage(context: Context, bitmap: Bitmap) {
    val framesDir = File(context.filesDir, "frames")
    if (!framesDir.exists()) {
        framesDir.mkdirs()
    }

    val file = File(framesDir, "frame_${System.currentTimeMillis()}.jpg")
    FileOutputStream(file).use { out ->
        bitmap.compress(Bitmap.CompressFormat.JPEG, 100, out)
    }

    Toast.makeText(context, "Saved to ${file.absolutePath}", Toast.LENGTH_SHORT).show()

    Log.d("CameraXImageProcessingFilePath", file.absolutePath)
}