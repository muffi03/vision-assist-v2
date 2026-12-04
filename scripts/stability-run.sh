#!/usr/bin/env bash
#
# Sustained-operation test (NFR-P7, NFR-R1).
#
#   ./scripts/stability-run.sh 15      15 minutes
#   ./scripts/stability-run.sh 60      60 minutes
#
# Starts a detection run and samples the readout every 30 seconds, recording
# throughput and per-stage latency so throttling shows up as a trend rather
# than as one number at the end. Writes a CSV next to the other benchmarks.
#
# NFR-P7 asks for >= 80% of initial throughput after 15 minutes. NFR-R1 asks
# for 60 minutes without a crash or restart; the process id is sampled too, so
# a silent restart cannot pass as continuous operation.
#
# The phone stays on USB for adb, which means it is charging. Charging makes
# the device run hotter, so this is the pessimistic thermal case for
# throttling and the optimistic case for battery — neither matches a walk.
# Say so when reporting it.
set -euo pipefail
cd "$(dirname "$0")/.."

MINUTES="${1:-15}"
PKG=org.mitwpu.visionassist
ANDROID_HOME="${ANDROID_HOME:-$HOME/Library/Android/sdk}"
export PATH="$ANDROID_HOME/platform-tools:$PATH"

OUT="docs/benchmarks/stability-${MINUTES}min-$(date +%Y%m%d-%H%M%S).csv"
INTERVAL=30

die() { printf '\nerror: %s\n' "$1" >&2; exit 1; }

command -v adb >/dev/null || die "adb not found"
[ "$(adb devices | grep -cw device)" -eq 1 ] || die "need exactly one device attached"

model=$(adb shell getprop ro.product.model | tr -d '\r')
printf '== %s, %s minutes, sampling every %ss\n' "$model" "$MINUTES" "$INTERVAL"

# Keep the screen on for the whole run: the pipeline stops with the display.
adb shell svc power stayon usb >/dev/null 2>&1 || true

adb logcat -c
adb shell am force-stop "$PKG"
adb shell am start -n "$PKG/.android.LiveActivity" >/dev/null
sleep 4

# Tap the start control wherever it is, rather than at a hardcoded point.
adb shell uiautomator dump /sdcard/u.xml >/dev/null 2>&1
bounds=$(adb shell cat /sdcard/u.xml 2>/dev/null | tr '<' '\n' \
    | grep "Start detection" | grep -oE 'bounds="\[[0-9]+,[0-9]+\]\[[0-9]+,[0-9]+\]"' | tail -1)
[ -n "$bounds" ] || die "could not find the start control on screen"
coords=$(echo "$bounds" | grep -oE '[0-9]+')
x0=$(echo "$coords" | sed -n 1p); y0=$(echo "$coords" | sed -n 2p)
x1=$(echo "$coords" | sed -n 3p); y1=$(echo "$coords" | sed -n 4p)
adb shell input tap $(( (x0 + x1) / 2 )) $(( (y0 + y1) / 2 ))
printf '   started\n'

pid0=$(adb shell pidof "$PKG" | tr -d '\r')
echo "elapsed_s,fps,detect_p50,detect_p95,depth_p50,segment_p50,glass_p50,glass_p95,pid,battery_c" > "$OUT"

samples=$(( MINUTES * 60 / INTERVAL ))
for i in $(seq 1 "$samples"); do
    sleep "$INTERVAL"
    elapsed=$(( i * INTERVAL ))

    line=$(adb logcat -d -s LivePipeline 2>/dev/null | sed 's/^.*LivePipeline: //')
    fps=$(echo "$line" | grep -oE 'frames +[0-9]+ at [0-9.]+ fps' | tail -1 | grep -oE '[0-9.]+ fps' | grep -oE '[0-9.]+')
    det=$(echo "$line" | grep -oE '^detect +[0-9]+ / [0-9]+ ms' | tail -1 | grep -oE '[0-9]+' | tr '\n' ' ')
    seg=$(echo "$line" | grep -oE '^depth / segment.*' | tail -1 | grep -oE '[0-9]+' | tr '\n' ' ')
    gla=$(echo "$line" | grep -oE '^glass->audio +[0-9]+ / [0-9]+ ms' | tail -1 | grep -oE '[0-9]+' | tr '\n' ' ')
    pid=$(adb shell pidof "$PKG" | tr -d '\r')
    temp=$(adb shell dumpsys battery 2>/dev/null | grep -i temperature | grep -oE '[0-9]+' | head -1)

    printf '%s,%s,%s,%s,%s,%s,%s,%s,%s,%s\n' \
        "$elapsed" "${fps:-}" \
        "$(echo "$det" | awk '{print $1}')" "$(echo "$det" | awk '{print $2}')" \
        "$(echo "$seg" | awk '{print $1}')" "$(echo "$seg" | awk '{print $3}')" \
        "$(echo "$gla" | awk '{print $1}')" "$(echo "$gla" | awk '{print $2}')" \
        "${pid:-GONE}" "$( [ -n "${temp:-}" ] && echo "scale=1; $temp/10" | bc || echo "" )" >> "$OUT"

    printf '   %4ss  %5s fps  pid %s\n' "$elapsed" "${fps:-?}" "${pid:-GONE}"
    [ "$pid" = "$pid0" ] || printf '   !! process changed (was %s) — NFR-R1 failed\n' "$pid0"
    adb logcat -c
done

printf '\n== done\n   %s\n' "$OUT"
first=$(awk -F, 'NR==2 && $2!="" {print $2; exit}' "$OUT")
last=$(awk -F, '$2!="" {v=$2} END {print v}' "$OUT")
if [ -n "$first" ] && [ -n "$last" ]; then
    pct=$(echo "scale=0; 100 * $last / $first" | bc)
    printf '   throughput %s -> %s fps (%s%% of initial; NFR-P7 wants >= 80%%)\n' "$first" "$last" "$pct"
fi
adb shell svc power stayon false >/dev/null 2>&1 || true
