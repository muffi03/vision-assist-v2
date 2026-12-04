#!/usr/bin/env bash
#
# Builds and runs the platform-independent core without Gradle or the Android
# SDK. Useful for working on fusion and audio logic on a laptop; the Android
# app still needs Android Studio.
#
#   ./build.sh            compile, then run the scenario checks
#   ./build.sh verify     scenario checks only (SRS 6.1)
#   ./build.sh demo       full trace of every scenario
#   ./build.sh demo mixed one scenario: clear|pedestrian|overhead|market|mixed
#   ./build.sh timing    where the clicks actually land in the rendered buffer
#   ./build.sh accuracy  precision, recall and F1 against scenario ground truth
#
set -euo pipefail
cd "$(dirname "$0")"

if ! command -v brew >/dev/null 2>&1; then
    echo "error: homebrew not found; install JDK 17 and kotlin manually" >&2
    exit 1
fi

JAVA_HOME="$(brew --prefix openjdk@17)/libexec/openjdk.jdk/Contents/Home"
export JAVA_HOME
export PATH="$JAVA_HOME/bin:$PATH"

if ! command -v kotlinc >/dev/null 2>&1; then
    echo "error: kotlinc not found. Run: brew install openjdk@17 kotlin" >&2
    exit 1
fi

KOTLIN_LIB="$(dirname "$(readlink -f "$(which kotlinc)")")/../libexec/lib"
CLASSES="build/classes"
CP="$CLASSES:$KOTLIN_LIB/kotlin-stdlib.jar"

# Recompile only when a source file is newer than the last build.
if [ ! -d "$CLASSES" ] || [ -n "$(find core/src sim/src -name '*.kt' -newer "$CLASSES" 2>/dev/null)" ]; then
    echo "compiling core + sim..."
    kotlinc core/src/main/kotlin sim/src/main/kotlin -d "$CLASSES"
    touch "$CLASSES"
fi

case "${1:-verify}" in
    verify) java -cp "$CP" org.mitwpu.visionassist.sim.VerifyKt ;;
    demo)   java -cp "$CP" org.mitwpu.visionassist.sim.DemoKt "${2:-}" ;;
    timing) java -cp "$CP" org.mitwpu.visionassist.sim.CueTiming ;;
    accuracy) java -cp "$CP" org.mitwpu.visionassist.sim.Accuracy ;;
    *)      echo "usage: $0 [verify|demo|timing|accuracy] [scenario]" >&2; exit 2 ;;
esac
