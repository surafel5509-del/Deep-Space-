package ai.lumen.app.engine

import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.Service
import android.content.Context
import android.content.Intent
import android.os.Build
import android.os.IBinder
import androidx.core.app.NotificationCompat
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.launch

/**
 * Foreground service that keeps a training run alive when the app is
 * backgrounded.
 *
 * Why this exists: Android may kill a background process at any time, and a
 * phone is exactly where a user will switch away during a long run. Training is
 * already chunked (see LumenSession.train), so at most one chunk is lost on
 * death — but a foreground service removes the death in the first place.
 *
 * State is exposed through [TrainingController], a process-wide singleton the
 * UI observes. There is deliberately no binder: the service is a lifetime
 * wrapper, not an API surface.
 */
class TrainingService : Service() {

    private val scope = CoroutineScope(SupervisorJob() + Dispatchers.Default)
    private var job: Job? = null

    override fun onBind(intent: Intent?): IBinder? = null

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        createChannel()
        startForeground(NOTIFICATION_ID, notification("Training LUMEN LITE…", 0))

        if (job?.isActive == true) return START_STICKY
        job = scope.launch {
            val request = TrainingController.request.value ?: return@launch stopSelf()
            val session = LumenSession(request.config, request.seed)
            try {
                TrainingController.session.value = session
                session.loadCorpus(request.corpus, request.config.vocabSize, request.valFrac)
                session.train(request.settings) { p ->
                    TrainingController.progress.value = p
                    updateNotification(p)
                }
                TrainingController.result.value =
                    if (session.save(request.outputFile)) session.paramCount else -1L
            } finally {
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
        mgr.notify(
            NOTIFICATION_ID,
            notification(
                "step ${p.step}/${p.totalSteps} · loss %.3f · ppl %.1f"
                    .format(p.loss, p.perplexity),
                (100 * p.step / p.totalSteps.coerceAtLeast(1)),
            ),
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
        val outputFile: java.io.File,
    )

    val request = MutableStateFlow<Request?>(null)
    val progress = MutableStateFlow<TrainProgress?>(null)
    val running = MutableStateFlow(false)
    val session = MutableStateFlow<LumenSession?>(null)
    /** Parameter count of the saved model, or -1 if saving failed. */
    val result = MutableStateFlow<Long?>(null)

    fun observeProgress(): StateFlow<TrainProgress?> = progress
}
