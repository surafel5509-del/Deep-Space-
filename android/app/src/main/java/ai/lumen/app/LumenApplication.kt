package ai.lumen.app

import android.app.Application
import android.content.Context
import java.io.File
import java.io.PrintWriter
import java.io.StringWriter
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale

/**
 * Records the last uncaught exception to a file so a crash is diagnosable.
 *
 * Why: the app previously died with "LUMEN AI has stopped" and nothing else —
 * no message, no trace, nothing a user can report. The handler below writes the
 * trace, and [LumenApplication.lastCrash] shows it inside the app on the next launch, so
 * a screenshot is enough to debug a device-only failure.
 */
class LumenApplication : Application() {

    override fun onCreate() {
        super.onCreate()
        // Give the engine its worker threads once, leaving a core for the UI.
        runCatching {
            ai.lumen.app.engine.NativeEngine.setThreads(
                (Runtime.getRuntime().availableProcessors() - 1).coerceAtLeast(1),
            )
        }

        val previous = Thread.getDefaultUncaughtExceptionHandler()
        Thread.setDefaultUncaughtExceptionHandler { thread, error ->
            runCatching { writeCrash(this, thread.name, error) }
            previous?.uncaughtException(thread, error)
        }
    }

    companion object {
        private const val FILE = "last_crash.txt"

        /** Full text of the most recent crash, or null. */
        fun lastCrash(context: Context): String? {
            val f = File(context.filesDir, FILE)
            return if (f.exists()) f.readText().takeIf { it.isNotBlank() } else null
        }

        fun clearCrash(context: Context) {
            File(context.filesDir, FILE).delete()
        }

        private fun writeCrash(context: Context, thread: String, error: Throwable) {
            val sw = StringWriter()
            PrintWriter(sw).use { error.printStackTrace(it) }
            val stamp = SimpleDateFormat("yyyy-MM-dd HH:mm:ss", Locale.US).format(Date())
            File(context.filesDir, FILE).writeText(
                "time: $stamp\nthread: $thread\n\n${sw}\n",
            )
        }
    }
}
