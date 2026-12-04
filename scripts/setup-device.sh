#!/usr/bin/env bash
#
# One-shot setup for a real Android device (or emulator).
#
#   ./scripts/setup-device.sh            check, push models, build, install
#   ./scripts/setup-device.sh --run      ...and launch the model check
#   ./scripts/setup-device.sh --live     ...and launch the live pipeline
#
# Models are pushed to app-private external storage rather than bundled, so
# this must run once per device. They survive reinstalls.
set -euo pipefail
cd "$(dirname "$0")/.."

ANDROID_HOME="${ANDROID_HOME:-$HOME/Library/Android/sdk}"
export ANDROID_HOME
export PATH="$ANDROID_HOME/platform-tools:$PATH"
PKG=org.mitwpu.visionassist
DEST="/sdcard/Android/data/$PKG/files/models"
# Every variant the app can load: the live pipeline picks three of these
# (see LiveActivity.Assets), and the accelerator sweep walks the rest.
# Pushing the union keeps a fresh device from failing at launch because a
# variant the sweep names was never transferred.
MODELS=(
  yolov8n_fp32
  yolov8n_fp16            # onnx2tf's float16-I/O export; kept as the control
  yolov8n_fp16-ptq
  yolov8n_416_fp32        # smaller input, same weights
  yolov8n_416_fp16-ptq    # live detector: smaller input, fp16 for the GPU
  midas_small_fp32        # live depth
  midas_small_fp16
  segformer_b0_cityscapes_fp32
  segformer_b0_cityscapes_fp16
  segformer_b0_ade_fp32
  segformer_b0_ade_384x288_fp32  # live segmenter: smaller mask, same labels
)

say() { printf '\n== %s\n' "$1"; }
die() { printf '\nerror: %s\n' "$1" >&2; exit 1; }

say "device"
command -v adb >/dev/null || die "adb not found; install Android platform-tools"
n=$(adb devices | grep -cw device || true)
[ "$n" -ge 1 ] || die "no device. Enable Developer options > USB debugging, use a DATA cable, and accept the RSA prompt on the phone."
[ "$n" -eq 1 ] || die "$n devices attached; unplug the others or set ANDROID_SERIAL"
adb devices | sed -n '2p'

# SI-1 requires API 29+, and the APK ships arm64 only (see abiFilters).
abi=$(adb shell getprop ro.product.cpu.abi | tr -d '\r')
sdk=$(adb shell getprop ro.build.version.sdk | tr -d '\r')
model=$(adb shell getprop ro.product.model | tr -d '\r')
printf '   %s — abi %s, API %s\n' "$model" "$abi" "$sdk"
[ "$sdk" -ge 29 ] || die "API $sdk is below the minSdk of 29 (SI-1)"
case "$abi" in
  arm64-v8a|armeabi-v7a) ;;
  *) die "abi $abi is not one the APK ships. Add it to ndk.abiFilters in androidApp/build.gradle.kts." ;;
esac
[ "$abi" = "armeabi-v7a" ] && echo "   note: 32-bit device — less address space; fp32 models may need the fp16 variants"


say "build"
JAVA_HOME="$(brew --prefix openjdk@17)/libexec/openjdk.jdk/Contents/Home"
export JAVA_HOME
gradle :androidApp:assembleDebug --console=plain -q
APK=androidApp/build/outputs/apk/debug/androidApp-debug.apk
printf '   %s MB\n' "$(echo "scale=1; $(stat -f%z "$APK")/1000000" | bc)"

say "install"
adb install -r "$APK" | tail -1
# The external files dir exists only once the app is installed.
adb shell mkdir -p "$DEST"

say "models"
for m in "${MODELS[@]}"; do
    src="models/tflite/$m.tflite"
    [ -f "$src" ] || die "missing $src — run the conversion chain first"
    want=$(stat -f%z "$src")
    got=$(adb shell "stat -c%s '$DEST/$m.tflite' 2>/dev/null || echo 0" | tr -d '\r')
    if [ "$got" = "$want" ]; then
        printf '   %-36s already present\n' "$m"
        continue
    fi
    printf '   %-36s pushing %s MB...\n' "$m" "$((want/1000000))"
    adb push "$src" "$DEST/" >/dev/null
    # adb has reported success on a zero-byte transfer before; verify.
    got=$(adb shell "stat -c%s '$DEST/$m.tflite'" | tr -d '\r')
    [ "$got" = "$want" ] || die "$m pushed as $got bytes, expected $want — re-run"
done

say "permissions"
adb shell pm grant "$PKG" android.permission.CAMERA 2>/dev/null && echo "   camera granted" || echo "   camera: grant it on first launch"

case "${1:-}" in
  --run)  say "launching model check";  adb shell am start -n "$PKG/$PKG.android.ModelCheckActivity" >/dev/null ;;
  --live) say "launching live pipeline"; adb shell am start -n "$PKG/$PKG.android.LiveActivity" >/dev/null ;;
  *) say "ready"; echo "   ./scripts/setup-device.sh --run    on-device model check + end-to-end pipeline"
     echo "   ./scripts/setup-device.sh --live   live camera pipeline"
     echo "   adb logcat -d | grep -E 'ModelCheck|LivePipeline'" ;;
esac
