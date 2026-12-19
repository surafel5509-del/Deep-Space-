package ai.lumen.app.engine

import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.Service
import android.content.Context
import android.content.Intent
import android.os.Build
import android.os.IBinder
import android.os.PowerManager
import android.util.Log
import androidx.core.app.NotificationCompat
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.launch
import java.io.File

/**
 * Foreground service that keeps a training run alive when the app is
 * backgrounded, and a partial wake lock so a sleeping screen cannot suspend the
 * CPU mid-run.
 *
 * Every failure inside the run is caught and published to
 * [TrainingController.error]: the app reports what broke instead of dying.
 */
class TrainingService : Service() {

    private val scope = CoroutineScope(SupervisorJob() + Dispatchers.Default)
    private var job: Job? = null

    override fun onBind(intent: Intent?): IBinder? = null

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        // Even starting the notification is guarded: on some OEM builds a
        // foreground-service restriction throws here, and that must surface as a
        // message, not as "LUMEN AI has stopped".
        try {
            createChannel()
            startForeground(NOTIFICATION_ID, notification("Starting…", 0))
        } catch (e: Throwable) {
            Log.e(TAG, "could not start foreground service", e)
            TrainingController.error.value =
                "Android refused to start the training service: ${e.message}"
            TrainingController.running.value = false
            stopSelf()
            return START_NOT_STICKY
        }
        if (job?.isActive == true) return START_STICKY

        val request = TrainingController.request.value
        if (request == null) {
            stopSelf()
            return START_STICKY
        }

        job = scope.launch {
            val pm = getSystemService(Context.POWER_SERVICE) as PowerManager
            val wake = pm.newWakeLock(PowerManager.PARTIAL_WAKE_LOCK, "lumen:training")
            wake.setReferenceCounted(false)
            wake.acquire(60 * 60 * 1000L)  // hard cap: one hour
            TrainingController.error.value = null
            try {
                val session = LumenSession(request.config, request.seed)
                TrainingController.session.value = session
                try {
                    session.loadCorpus(request.corpus, request.config.vocabSize, request.valFrac)
                    session.train(request.settings) { p ->
                        TrainingController.progress.value = p
                        updateNotification(p)
                    }
                    val saved = session.save(request.outputFile)
                    TrainingController.result.value = if (saved) session.paramCount else -1L
                    if (!saved) TrainingController.error.value = "training finished but saving failed"
                } finally {
                    session.close()
                }
            } catch (e: Throwable) {
                Log.e(TAG, "training failed", e)
                TrainingController.error.value = e.message ?: e.toString()
            } finally {
                if (wake.isHeld) wake.release()
                TrainingController.session.value = null
                TrainingController.running.value = false
                stopSelf()
            }
        }
        return START_STICKY
    }

    override fun onDestroy() {
        job?.cancel()
        scope.cancel()
        super.onDestroy()
    }

    private fun updateNotification(p: TrainProgress) {
        val mgr = getSystemService(Context.NOTIFICATION_SERVICE) as NotificationManager
        val text = "step ${p.step}/${p.totalSteps} · loss ${"%.3f".format(p.loss)} · " +
            "ppl ${"%.1f".format(p.perplexity)}"
        mgr.notify(
            NOTIFICATION_ID,
            notification(text, (100 * p.step / p.totalSteps.coerceAtLeast(1))),
        )
    }

    private fun notification(text: String, progress: Int): Notification {
        val builder = NotificationCompat.Builder(this, CHANNEL_ID)
            .setContentTitle("LUMEN training")
            .setContentText(text)
            .setSmallIcon(android.R.drawable.stat_sys_download)
            .setOngoing(true)
            .setOnlyAlertOnce(true)
        if (progress > 0) builder.setProgress(100, progress, false)
        return builder.build()
    }

    private fun createChannel() {
        if (Build.VERSION.SDK_INT < Build.VERSION_CODES.O) return
        val mgr = getSystemService(Context.NOTIFICATION_SERVICE) as NotificationManager
        mgr.createNotificationChannel(
            NotificationChannel(CHANNEL_ID, "Training", NotificationManager.IMPORTANCE_LOW),
        )
    }

    companion object {
        private const val TAG = "LumenTraining"
        private const val CHANNEL_ID = "lumen_training"
        private const val NOTIFICATION_ID = 42

        fun start(context: Context) {
            val intent = Intent(context, TrainingService::class.java)
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
                context.startForegroundService(intent)
            } else {
                context.startService(intent)
            }
        }

        fun stop(context: Context) {
            context.stopService(Intent(context, TrainingService::class.java))
        }
    }
}

/** Process-wide training state shared by the service and the UI. */
object TrainingController {
    data class Request(
        val config: LumenConfig,
        val settings: TrainSettings,
        val corpus: String,
        val valFrac: Float,
        val seed: Long,
        val outputFile: File,
    )

    val request = MutableStateFlow<Request?>(null)
    val progress = MutableStateFlow<TrainProgress?>(null)
    val running = MutableStateFlow(false)
    val session = MutableStateFlow<LumenSession?>(null)
    /** Parameter count of the saved model, or -1 if saving failed. */
    val result = MutableStateFlow<Long?>(null)
    /** Human-readable failure message, if the run died. */
    val error = MutableStateFlow<String?>(null)

    fun observeProgress(): StateFlow<TrainProgress?> = progress

    fun reset() {
        progress.value = null
        result.value = null
        error.value = null
    }
}
