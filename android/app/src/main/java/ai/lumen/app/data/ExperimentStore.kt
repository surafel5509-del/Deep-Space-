package ai.lumen.app.data

import android.content.ContentValues
import android.content.Context
import android.database.sqlite.SQLiteDatabase
import android.database.sqlite.SQLiteOpenHelper

/**
 * Local experiment store (SQLite, no ORM).
 *
 * Schema mirrors what the C++ trainer writes to metrics.jsonl so the two can be
 * reconciled: one row per logged step, plus a row per finished model. Using a
 * plain SQLiteOpenHelper keeps the APK small and avoids annotation processing.
 */
class ExperimentStore(context: Context) :
    SQLiteOpenHelper(context, "lumen.db", null, DATABASE_VERSION) {

    override fun onCreate(db: SQLiteDatabase) {
        db.execSQL(
            """
            CREATE TABLE experiments (
              id INTEGER PRIMARY KEY AUTOINCREMENT,
              name TEXT NOT NULL,
              config TEXT NOT NULL,
              params INTEGER NOT NULL,
              created_at INTEGER NOT NULL,
              steps_done INTEGER NOT NULL DEFAULT 0,
              best_val REAL
            )
            """.trimIndent()
        )
        db.execSQL(
            """
            CREATE TABLE metrics (
              id INTEGER PRIMARY KEY AUTOINCREMENT,
              experiment_id INTEGER NOT NULL REFERENCES experiments(id) ON DELETE CASCADE,
              step INTEGER NOT NULL,
              loss REAL,
              val_loss REAL,
              grad_norm REAL,
              tokens INTEGER
            )
            """.trimIndent()
        )
        db.execSQL("CREATE INDEX idx_metrics_exp ON metrics(experiment_id, step)")
        db.execSQL(
            """
            CREATE TABLE models (
              id INTEGER PRIMARY KEY AUTOINCREMENT,
              experiment_id INTEGER REFERENCES experiments(id) ON DELETE SET NULL,
              name TEXT NOT NULL,
              path TEXT NOT NULL,
              params INTEGER NOT NULL,
              bytes INTEGER NOT NULL,
              created_at INTEGER NOT NULL
            )
            """.trimIndent()
        )
    }

    override fun onUpgrade(db: SQLiteDatabase, oldVersion: Int, newVersion: Int) {
        // Experiments are cheap to re-run and expensive to migrate; drop and
        // rebuild rather than risk a half-migrated metrics table.
        db.execSQL("DROP TABLE IF EXISTS metrics")
        db.execSQL("DROP TABLE IF EXISTS models")
        db.execSQL("DROP TABLE IF EXISTS experiments")
        onCreate(db)
    }

    fun createExperiment(name: String, config: String, params: Long): Long {
        val cv = ContentValues().apply {
            put("name", name)
            put("config", config)
            put("params", params)
            put("created_at", System.currentTimeMillis())
        }
        return writableDatabase.insert("experiments", null, cv)
    }

    fun logMetric(experimentId: Long, step: Int, loss: Double, gradNorm: Double,
                  tokens: Long, valLoss: Double? = null) {
        val cv = ContentValues().apply {
            put("experiment_id", experimentId)
            put("step", step)
            put("loss", loss)
            put("grad_norm", gradNorm)
            put("tokens", tokens)
            if (valLoss != null) put("val_loss", valLoss)
        }
        writableDatabase.insert("metrics", null, cv)
        if (valLoss != null) {
            writableDatabase.execSQL(
                "UPDATE experiments SET best_val = " +
                    "CASE WHEN best_val IS NULL OR ? < best_val THEN ? ELSE best_val END " +
                    "WHERE id = ?",
                arrayOf(valLoss, valLoss, experimentId),
            )
        }
        writableDatabase.execSQL(
            "UPDATE experiments SET steps_done = MAX(steps_done, ?) WHERE id = ?",
            arrayOf(step, experimentId),
        )
    }

    fun recordModel(experimentId: Long?, name: String, path: String, params: Long,
                    bytes: Long) {
        val cv = ContentValues().apply {
            put("experiment_id", experimentId)
            put("name", name)
            put("path", path)
            put("params", params)
            put("bytes", bytes)
            put("created_at", System.currentTimeMillis())
        }
        writableDatabase.insert("models", null, cv)
    }

    data class ExperimentRow(
        val id: Long, val name: String, val config: String,
        val stepsDone: Int, val bestVal: Double?,
    )

    fun recentExperiments(limit: Int = 20): List<ExperimentRow> {
        val out = mutableListOf<ExperimentRow>()
        readableDatabase.rawQuery(
            """
            SELECT id, name, config, steps_done, best_val FROM experiments
            ORDER BY created_at DESC LIMIT ?
            """.trimIndent(),
            arrayOf(limit.toString()),
        ).use { c ->
            while (c.moveToNext()) {
                out += ExperimentRow(
                    id = c.getLong(0),
                    name = c.getString(1),
                    config = c.getString(2),
                    stepsDone = c.getInt(3),
                    bestVal = if (c.isNull(4)) null else c.getDouble(4),
                )
            }
        }
        return out
    }

    fun lossSeries(experimentId: Long): List<Pair<Int, Double>> {
        val out = mutableListOf<Pair<Int, Double>>()
        readableDatabase.rawQuery(
            "SELECT step, loss FROM metrics WHERE experiment_id = ? AND loss IS NOT NULL " +
                "ORDER BY step", arrayOf(experimentId.toString()),
        ).use { c ->
            while (c.moveToNext()) out += c.getInt(0) to c.getDouble(1)
        }
        return out
    }

    companion object {
        private const val DATABASE_VERSION = 1
    }
}
