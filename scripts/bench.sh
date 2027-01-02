#!/usr/bin/env bash
# Benchmarks the real models through the REPL and keeps the generated text and audio.
#
# usage: [VOICE=sample.wav|default] scripts/bench.sh [llmvoice_cpp] [models folder] [--tts <model.gguf> <mmproj.gguf>]
# VOICE: clone this voice instead of designing one, for models without voice design. Uses a transcript.txt next to it.
#        default: the built-in voice of the model.
# Output: out/bench/ in the working directory. Needs no audio device. Windows: run in the MSYS2 shell.
set -euo pipefail
export LC_ALL=C

repo=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
exe=${1:-$repo/cpp/build/release/bin/llmvoice_cpp}
models=${2:-$repo/models}
shift $(($# < 2 ? $# : 2))

fail() {
    echo "benchmark failed: $*" >&2
    exit 1
}

command -v "$exe" > /dev/null || fail "$exe not found, build it first or pass its path"
[ -d "$models" ] || fail "models folder $models not found"
exe=$(cd "$(dirname "$exe")" && pwd)/$(basename "$exe")
models=$(cd "$models" && pwd)

# the REPL runs in another folder
options=()
for option in "$@"; do
    [ ! -f "$option" ] || option=$(realpath "$option")
    options+=("$option")
done
voice=("voice-design" "An old man with a deep, calm voice." "42")
if [ "${VOICE:-}" = default ]; then
    voice=("default")
elif [ -n "${VOICE:-}" ]; then
    [ -f "$VOICE" ] || fail "$VOICE not found"
    voice=("base" "$(realpath "$VOICE")" "")
fi

out=$PWD/out/bench
mkdir -p "$out"
cd "$out" # the REPL writes its log to out/ in the working directory
rm -rf tts pipeline out input.txt repl.txt stderr.txt llmvoice.log results.md

# Replies should stay below 30 s of audio: beyond that, TTS waits for the playback, which distorts its timing.
prompt="Describe the sea in three short sentences."
printf '%s\n' "${voice[@]}" > input.txt
cat >> input.txt <<EOF
/think off
/save-voice tts The old lighthouse has guided ships along this coast for more than a hundred years.
/save-voice pipeline
$prompt
/tts-mode off
/clear
$prompt
/quit
EOF

echo "benchmarking, this takes a few minutes on a CPU..."
"$exe" "$models" ${options[@]+"${options[@]}"} < input.txt > repl.txt 2> stderr.txt &
pid=$!
trap 'kill "$pid" 2> /dev/null || true' EXIT

# the kernel tracks the peak itself, so the last sample counts; Linux only
peakKb=
while kill -0 "$pid" 2> /dev/null; do
    sample=$(awk '/^VmHWM/ { print $2 }' "/proc/$pid/status" 2> /dev/null || true)
    peakKb=${sample:-$peakKb}
    sleep 0.5
done
status=0
wait "$pid" || status=$?
trap - EXIT
[ -f out/llmvoice.log ] && mv out/llmvoice.log . && rmdir out

if [ "$status" -ne 0 ]; then
    tail -n 5 stderr.txt >&2
    fail "the REPL exited with $status, see $out"
fi
# the REPL survives failed commands
if grep -E '^error: |^(> )*[a-z ]+ failed: |voice not saved' repl.txt >&2; then
    fail "see $out"
fi
for dir in tts pipeline; do
    # 44 bytes: WAV header without audio
    [ -f $dir/sample.wav ] && [ "$(wc -c < $dir/sample.wav)" -gt 44 ] || fail "no audio in $out/$dir"
    [ -s $dir/transcript.txt ] || fail "no text in $out/$dir"
done

# First capture group of every matching log line.
logged() {
    sed -nE "s/.*$1.*/\1/p" llmvoice.log
}

load=$(logged 'models loaded in ([0-9.]+) s')
warmup=$(logged 'warmup took ([0-9.]+) s')
firstAudio=$(logged 'first audio after ([0-9.]+) s')
# LLM: pipeline, then alone
firstToken=$(logged 'LLM: [0-9]+ tokens, first after ([0-9.]+) s' | sed -n 2p)
tokenRates=$(logged 'LLM: .* ([0-9.]+) tokens\/s')
voiceDesign=$(logged 'voice designed in ([0-9.]+) s')
# TTS, one line per segment: the fixed text, then the pipeline
rtfs=$(logged 'TTS: .*RTF ([0-9.]+)')
ttsFirstAudio=$(logged 'TTS: .*first after ([0-9.]+) s' | sed -n 1p)
pipelineRtfs=$(sed -n '2,$p' <<< "$rtfs" | paste -sd ' ' -)

for value in "$load" "$warmup" "$firstAudio" "$firstToken" "$(sed -n 2p <<< "$tokenRates")" "$pipelineRtfs"; do
    [ -n "$value" ] || fail "timings are missing in $out/llmvoice.log"
done

cpu=$(sed -nE 's/^model name[^:]*: *//p' /proc/cpuinfo 2> /dev/null | head -n 1 || true)
peak=$([ -n "$peakKb" ] && awk "BEGIN { printf \"%.1f GB\", $peakKb / 1024 / 1024 }" || echo "n/a")

cat > results.md <<EOF
| Benchmark | Result |
|---|---|
| Commit | $(git -C "$repo" rev-parse --short HEAD 2> /dev/null || echo unknown) |
| CPU | ${cpu:-unknown}, $(nproc) threads |
| TTS model | $(logged 'TTS model: (.+), [0-9]+ Hz') |
| TTS backend | $(logged 'mtmd_backends: using (.+) backend') |
| Model load | $load s |
| Voice design | ${voiceDesign:+$voiceDesign s} |
| Warmup | $warmup s |
| LLM alone: first token | $firstToken s |
| LLM alone: speed | $(sed -n 2p <<< "$tokenRates") tokens/s |
| TTS alone: first audio | $ttsFirstAudio s |
| TTS alone: real-time factor¹ | $(sed -n 1p <<< "$rtfs") |
| Pipeline: first audio | $firstAudio s |
| Pipeline: LLM speed | $(sed -n 1p <<< "$tokenRates") tokens/s |
| Pipeline: TTS real-time factor¹, per segment | $pipelineRtfs |
| Peak RAM | $peak |

¹ Generation time / audio duration: below 1 is faster than real time.

Reply: $(cat pipeline/transcript.txt)
EOF

cat results.md
echo
echo "text, audio and logs: $out"
