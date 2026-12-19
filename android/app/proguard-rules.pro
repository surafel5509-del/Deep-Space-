# PROJECT LUMEN AI — R8 rules.
#
# The JNI bridge is looked up by *name* at runtime: Kotlin `external fun foo` in
# the `NativeEngine` object resolves to Java_ai_lumen_app_engine_NativeEngine_foo.
# If R8 renames or removes that class or those methods, the library loads but
# every native call fails with UnsatisfiedLinkError — a failure that only shows
# up on a device, not at build time. Hence the explicit keeps.

-keep class ai.lumen.app.engine.NativeEngine { *; }
-keepclasseswithmembernames class * {
    native <methods>;
}

# Kotlin metadata and coroutines are fine to keep as-is; these are the defaults
# that matter for a Compose app.
-dontwarn org.jetbrains.annotations.**
