package ai.lumen.app.engine

import android.app.ActivityManager
import android.content.Context
import android.content.Intent
import android.content.IntentFilter
import android.os.BatteryManager
import android.os.Build
import android.os.PowerManager
import android.os.StatFs
import android.os.Environment
import java.io.File

/**
 * Hardware-aware limits.
 *
 * The point is not to detect the device model — it is to refuse configurations
 * that would be killed by the OS mid-run and to shrink batch size when the
 * phone is hot or the battery is low. Every number here is measured on the
 * device at runtime; nothing is assumed from a device list.
 */
data class HardwareProfile(
    val totalRamMb: Long,
    val availableRamMb: Long,
    val lowRamDevice: Boolean,
    val cores: Int,
    val storageFreeMb: Long,
    val thermalStatus: Int,
    val batteryPercent: Int,
    val charging: Boolean,
    val bigCoreCount: Int,
) {
    /** Fraction of free RAM we are willing to let the engine use. */
    val safeBudgetMb: Long get() = (availableRamMb * 0.35).toLong().coerceAtMost(768)

    val thermallyThrottled: Boolean
        get() = thermalStatus >= PowerManager.THERMAL_STATUS_MODERATE

    val batteryConstrained: Boolean
        get() = !charging && batteryPercent < 20

    /**
     * Picks the largest model whose weights+grads+Adam state fit the budget.
     * Falls back to the nano preset on very small or throttled devices.
     */
    fun recommendConfig(vocabSize: Int = 512): LumenConfig {
        val presets = listOf(
            LumenConfig(vocabSize, 96, 4, 3, 96, 4, 0.1f, true),
            LumenConfig(vocabSize, 64, 4, 2, 64, 4, 0.0f, true),
            LumenConfig(vocabSize, 32, 2, 1, 64, 4, 0.0f, true),
        )
        val budget = if (lowRamDevice) minOf(safeBudgetMb, 256) else safeBudgetMb
        return presets.firstOrNull { it.trainingMemoryMb() < budget * 0.8 } ?: presets.last()
    }

    fun recommendedBatch(config: LumenConfig): Int = when {
        thermallyThrottled -> 2
        batteryConstrained -> 2
        totalRamMb >= 6000 -> 16
        totalRamMb >= 4000 -> 8
        else -> 4
    }

    fun describeThermal(): String = when (thermalStatus) {
        PowerManager.THERMAL_STATUS_NONE -> "nominal"
        PowerManager.THERMAL_STATUS_LIGHT -> "light"
        PowerManager.THERMAL_STATUS_MODERATE -> "moderate — throttling batch size"
        PowerManager.THERMAL_STATUS_SEVERE -> "severe — training paused recommended"
        PowerManager.THERMAL_STATUS_CRITICAL -> "critical"
        else -> "emergency"
    }

    companion object {
        /**
         * Conservative defaults used when a platform service throws: better a
         * small batch size than a dead screen.
         */
        fun fallback(): HardwareProfile = HardwareProfile(
            totalRamMb = 2048,
            availableRamMb = 1024,
            lowRamDevice = false,
            cores = Runtime.getRuntime().availableProcessors(),
            storageFreeMb = 0,
            thermalStatus = PowerManager.THERMAL_STATUS_NONE,
            batteryPercent = 100,
            charging = true,
            bigCoreCount = 4,
        )

        fun read(context: Context): HardwareProfile {
            val am = context.getSystemService(Context.ACTIVITY_SERVICE) as ActivityManager
            val mi = ActivityManager.MemoryInfo().also { am.getMemoryInfo(it) }
            val pm = context.getSystemService(Context.POWER_SERVICE) as PowerManager

            val battery = context.registerReceiver(
                null, IntentFilter(Intent.ACTION_BATTERY_CHANGED)
            )
            val level = battery?.getIntExtra(BatteryManager.EXTRA_LEVEL, 0) ?: 0
            val scale = battery?.getIntExtra(BatteryManager.EXTRA_SCALE, 100) ?: 100
            val charging = (battery?.getIntExtra(BatteryManager.EXTRA_STATUS, -1)
                ?: -1) == BatteryManager.BATTERY_STATUS_CHARGING

            val stat = StatFs(Environment.getDataDirectory().path)
            val freeMb = stat.availableBytes / (1024 * 1024)

            return HardwareProfile(
                totalRamMb = mi.totalMem / (1024 * 1024),
                availableRamMb = mi.availMem / (1024 * 1024),
                lowRamDevice = am.isLowRamDevice,
                cores = Runtime.getRuntime().availableProcessors(),
                storageFreeMb = freeMb,
                thermalStatus = if (Build.VERSION.SDK_INT >= 29) pm.currentThermalStatus
                else PowerManager.THERMAL_STATUS_NONE,
                batteryPercent = if (scale > 0) level * 100 / scale else 0,
                charging = charging,
                bigCoreCount = File("/sys/devices/system/cpu")
                    .listFiles { f -> f.name.matches(Regex("cpu[0-9]+")) }?.size ?: 1,
            )
        }
    }
}
