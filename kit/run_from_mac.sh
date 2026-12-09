#!/usr/bin/env bash
# Deploy over the same SSH connections as the archived campaigns.
set -euo pipefail
cd "$(dirname "$0")"
usage() {
    echo "Usage: $0 {jetson|pi} deploy"
    echo "       $0 {jetson|pi} {smoke|pilot|campaign|collect} {n1|n3|e2|e5|c1|b1} [train|infer]"
    echo "       $0 jetson x1 {mode15|restore}"
    echo "       $0 jetson x1 {session|collect} {1|2|3|4}"
    echo "       $0 {jetson|pi} t1 {smoke|campaign|collect}"
    echo "       $0 jetson s1 {convert|smoke|calibrate|collect}"
    echo "       $0 jetson t2 {smoke|campaign|collect}"
    echo "       $0 pi p1 {smoke|campaign|collect}"
    echo "       $0 jetson t3 {smoke|reboot}"
    echo "       $0 jetson t3 {session|collect} {1|2|3}"
    echo "       $0 jetson g2 {smoke|reboot}"
    echo "       $0 jetson g2 {session|collect} {1|2|3|4}"
    echo "       $0 {jetson|pi} l1 {smoke|campaign|profile|collect}"
    echo "       $0 {jetson|pi} d1 {smoke|campaign|collect}"
    echo "       $0 jetson t4 {build|smoke|reboot|session|collect}"
    exit 2
}
[[ $# -ge 2 ]] || usage
board=$1
action=$2
case "$board" in
    jetson) host=${JETSON_HOST:?set JETSON_HOST=user@jetson-host} ;;
    pi) host=${PI_HOST:?set PI_HOST=user@pi-host} ;;
    *) usage ;;
esac
ssh_opts=(-i "${MLB_SSH_KEY:-$HOME/.ssh/id_ed25519}" -o ConnectTimeout=15 -o ServerAliveInterval=30 -o ServerAliveCountMax=6)
connection_dir=$(mktemp -d /tmp/mlb-ssh.XXXXXXXX)
control_path="$connection_dir/ssh"
ssh_opts+=(-o ControlMaster=auto -o ControlPersist=60 -o "ControlPath=$control_path")
cleanup() {
    if [[ -S "$control_path" ]]; then
        ssh "${ssh_opts[@]}" -O exit "$host" >/dev/null 2>&1 || true
    fi
    rm -f "$control_path"
    rmdir "$connection_dir"
}
trap cleanup EXIT

if [[ "$action" == deploy && $# == 2 ]]; then
    COPYFILE_DISABLE=1 tar --no-xattrs --exclude='__pycache__' -czf - \
        run.py reproduction.py summarize.py geometry.py common jetson pi x1_crossover t1_complete_task s1_selection t2_detector t3_detector g2_grouping p1_pipeline l1_loop_ladder d1_dataloader t4_fp16 PROTOCOL_*.md |
        ssh -T "${ssh_opts[@]}" "$host" \
            'mkdir -p "$HOME/MLB_Linpack_Experiments" && tar -xzf - -C "$HOME/MLB_Linpack_Experiments"'
    exit
fi
wait_up() {
    for _ in $(seq 1 30); do
        if ssh -T "${ssh_opts[@]}" "$host" true 2>/dev/null; then return 0; fi
        echo "Waiting for $host to come back..."
        sleep 10
    done
    echo "$host did not answer within 5 minutes." >&2
    return 1
}
if [[ "$action" == x1 ]]; then
    [[ "$board" == jetson && $# -ge 3 ]] || usage
    step=$3
    case "$step:${4:-}" in
        mode15:)
            ssh -t "${ssh_opts[@]}" "$host" 'sudo nvpmodel -m 2; nvpmodel -q; sudo reboot' || true
            echo "Rebooting in the 15 W mode. Next: bash run_from_mac.sh jetson x1 session 1"
            exit ;;
        restore:)
            ssh -t "${ssh_opts[@]}" "$host" 'sudo nvpmodel -m 1; nvpmodel -q; sudo reboot' || true
            echo "Rebooting in the 10 W mode."
            exit ;;
        session:[1-4]|collect:[1-4]) k=$4 ;;
        *) usage ;;
    esac
    archive="MLB_X1_SQ192_Crossover_session_${k}.tar.gz"
    collect_x1() {
        result_dir=${MLB_RETURN_DIR:-"$HOME/Downloads"}
        mkdir -p "$result_dir"
        local tmp
        tmp=$(mktemp "$result_dir/.MLB.XXXXXXXX") || return
        if ssh -T "${ssh_opts[@]}" "$host" "cat -- \"\$HOME/$archive\"" >"$tmp" &&
            gzip -t "$tmp" && mv "$tmp" "$result_dir/$archive"; then
            echo "Results: $result_dir/$archive"
        else
            rm -f "$tmp"
            echo "Download failed. Rerun: bash run_from_mac.sh jetson x1 collect $k" >&2
            return 1
        fi
    }
    if [[ "$step" == collect ]]; then collect_x1; exit; fi
    wait_up
    code=0
    ssh -t "${ssh_opts[@]}" "$host" "python3 -u ~/MLB_Linpack_Experiments/x1_crossover/run_crossover.py --session $k" || code=$?
    collect_x1 || code=1
    if [[ "$code" == 0 && "$k" -lt 4 ]]; then
        echo "Session $k done. Rebooting the Jetson for session $((k + 1))."
        ssh -t "${ssh_opts[@]}" "$host" 'sudo reboot' || true
        echo "Next: bash run_from_mac.sh jetson x1 session $((k + 1))"
    elif [[ "$code" == 0 ]]; then
        echo "All four sessions done. Restore 10 W with: bash run_from_mac.sh jetson x1 restore"
    else
        echo "Session $k failed. Rerun the same command. It resumes at the first incomplete block." >&2
    fi
    exit "$code"
fi
if [[ "$action" == t3 ]]; then
    [[ "$board" == jetson && $# -ge 3 ]] || usage
    step=$3
    case "$step:${4:-}" in
        smoke:) archive="MLB_T3_smoke.tar.gz" ;;
        reboot:)
            ssh -t "${ssh_opts[@]}" "$host" 'sudo reboot' || true
            echo "Rebooting the Jetson. Next: bash run_from_mac.sh jetson t3 session 1"
            exit ;;
        session:[1-3]|collect:[1-3]) k=$4; archive="MLB_T3_session_${k}.tar.gz" ;;
        *) usage ;;
    esac
    collect_t3() {
        result_dir=${MLB_RETURN_DIR:-"$HOME/Downloads"}
        mkdir -p "$result_dir"
        local tmp
        tmp=$(mktemp "$result_dir/.MLB.XXXXXXXX") || return
        if ssh -T "${ssh_opts[@]}" "$host" "cat -- \"\$HOME/$archive\"" >"$tmp" &&
            gzip -t "$tmp" && mv "$tmp" "$result_dir/$archive"; then
            echo "Results: $result_dir/$archive"
        else
            rm -f "$tmp"
            echo "Download failed. Rerun: bash run_from_mac.sh jetson t3 collect ${k:-1}" >&2
            return 1
        fi
    }
    if [[ "$step" == collect ]]; then collect_t3; exit; fi
    wait_up
    code=0
    if [[ "$step" == smoke ]]; then
        ssh -t "${ssh_opts[@]}" "$host" "python3 -u ~/MLB_Linpack_Experiments/t3_detector/run_t3.py --phase smoke" || code=$?
        collect_t3 || code=1
        exit "$code"
    fi
    ssh -t "${ssh_opts[@]}" "$host" "python3 -u ~/MLB_Linpack_Experiments/t3_detector/run_t3.py --phase session --session $k" || code=$?
    collect_t3 || code=1
    if [[ "$code" == 0 && "$k" -lt 3 ]]; then
        echo "Session $k done. Rebooting the Jetson for session $((k + 1))."
        ssh -t "${ssh_opts[@]}" "$host" 'sudo reboot' || true
        echo "Next: bash run_from_mac.sh jetson t3 session $((k + 1))"
    elif [[ "$code" == 0 ]]; then
        echo "All three sessions done. Send ~/Downloads/MLB_T3_session_{1,2,3}.tar.gz"
    else
        echo "Session $k failed. Rebooting. Then rerun the same command." >&2
        ssh -t "${ssh_opts[@]}" "$host" 'sudo reboot' || true
    fi
    exit "$code"
fi
if [[ "$action" == p1 ]]; then
    [[ $# == 3 && "$board" == pi ]] || usage
    step=$3
    archive="MLB_P1_pi_results.tar.gz"
    collect_p1() {
        result_dir=${MLB_RETURN_DIR:-"$HOME/Downloads"}
        mkdir -p "$result_dir"
        local tmp
        tmp=$(mktemp "$result_dir/.MLB.XXXXXXXX") || return
        if ssh -T "${ssh_opts[@]}" "$host" "cat -- \"\$HOME/$archive\"" >"$tmp" &&
            gzip -t "$tmp" && mv "$tmp" "$result_dir/$archive"; then
            echo "Results: $result_dir/$archive"
        else
            rm -f "$tmp"
            echo "Download failed. Rerun: bash run_from_mac.sh pi p1 collect" >&2
            return 1
        fi
    }
    case "$step" in
        collect) collect_p1; exit ;;
        smoke|campaign) ;;
        *) usage ;;
    esac
    code=0
    ssh -t "${ssh_opts[@]}" "$host" "sudo -v && python3 -u ~/MLB_Linpack_Experiments/p1_pipeline/run_p1.py --phase $step" || code=$?
    collect_p1 || code=1
    exit "$code"
fi
if [[ "$action" == t2 ]]; then
    [[ $# == 3 && "$board" == jetson ]] || usage
    step=$3
    archive="MLB_T2_detector_results.tar.gz"
    collect_t2() {
        result_dir=${MLB_RETURN_DIR:-"$HOME/Downloads"}
        mkdir -p "$result_dir"
        local tmp
        tmp=$(mktemp "$result_dir/.MLB.XXXXXXXX") || return
        if ssh -T "${ssh_opts[@]}" "$host" "cat -- \"\$HOME/$archive\"" >"$tmp" &&
            gzip -t "$tmp" && mv "$tmp" "$result_dir/$archive"; then
            echo "Results: $result_dir/$archive"
        else
            rm -f "$tmp"
            echo "Download failed. Rerun: bash run_from_mac.sh jetson t2 collect" >&2
            return 1
        fi
    }
    case "$step" in
        collect) collect_t2; exit ;;
        smoke|campaign) ;;
        *) usage ;;
    esac
    code=0
    ssh -t "${ssh_opts[@]}" "$host" "python3 -u ~/MLB_Linpack_Experiments/t2_detector/run_t2.py --phase $step" || code=$?
    collect_t2 || code=1
    exit "$code"
fi
if [[ "$action" == g2 ]]; then
    [[ "$board" == jetson && $# -ge 3 ]] || usage
    step=$3
    case "$step:${4:-}" in
        smoke:) archive="MLB_G2_smoke.tar.gz" ;;
        reboot:)
            ssh -t "${ssh_opts[@]}" "$host" 'sudo reboot' || true
            echo "Rebooting the Jetson. Next: bash run_from_mac.sh jetson g2 session 1"
            exit ;;
        session:[1-4]|collect:[1-4]) k=$4; archive="MLB_G2_session_${k}.tar.gz" ;;
        *) usage ;;
    esac
    collect_g2() {
        result_dir=${MLB_RETURN_DIR:-"$HOME/Downloads"}
        mkdir -p "$result_dir"
        local tmp
        tmp=$(mktemp "$result_dir/.MLB.XXXXXXXX") || return
        if ssh -T "${ssh_opts[@]}" "$host" "cat -- \"\$HOME/$archive\"" >"$tmp" &&
            gzip -t "$tmp" && mv "$tmp" "$result_dir/$archive"; then
            echo "Results: $result_dir/$archive"
        else
            rm -f "$tmp"
            echo "Download failed. Rerun: bash run_from_mac.sh jetson g2 collect ${k:-1}" >&2
            return 1
        fi
    }
    if [[ "$step" == collect ]]; then collect_g2; exit; fi
    wait_up
    code=0
    if [[ "$step" == smoke ]]; then
        ssh -t "${ssh_opts[@]}" "$host" "python3 -u ~/MLB_Linpack_Experiments/g2_grouping/run_g2.py --phase smoke" || code=$?
        collect_g2 || code=1
        exit "$code"
    fi
    ssh -t "${ssh_opts[@]}" "$host" "python3 -u ~/MLB_Linpack_Experiments/g2_grouping/run_g2.py --phase session --session $k" || code=$?
    collect_g2 || code=1
    if [[ "$code" == 0 && "$k" -lt 4 ]]; then
        echo "Session $k done. Rebooting the Jetson for session $((k + 1))."
        ssh -t "${ssh_opts[@]}" "$host" 'sudo reboot' || true
        echo "Next: bash run_from_mac.sh jetson g2 session $((k + 1))"
    elif [[ "$code" == 0 ]]; then
        echo "All four sessions done. Analyze with: python3 g2_grouping/analyze_g2.py ~/Downloads/G2_analysis ~/Downloads/MLB_G2_session_{1,2,3,4}.tar.gz"
    else
        echo "Session $k failed. Reboot the Jetson, then rerun the same command." >&2
        ssh -t "${ssh_opts[@]}" "$host" 'sudo reboot' || true
    fi
    exit "$code"
fi
if [[ "$action" == s1 ]]; then
    [[ $# == 3 && "$board" == jetson ]] || usage
    step=$3
    archive="MLB_S1_jetson_calibration_results.tar.gz"
    collect_s1() {
        result_dir=${MLB_RETURN_DIR:-"$HOME/Downloads"}
        mkdir -p "$result_dir"
        local tmp
        tmp=$(mktemp "$result_dir/.MLB.XXXXXXXX") || return
        if ssh -T "${ssh_opts[@]}" "$host" "cat -- \"\$HOME/$archive\"" >"$tmp" &&
            gzip -t "$tmp" && mv "$tmp" "$result_dir/$archive"; then
            echo "Results: $result_dir/$archive"
        else
            rm -f "$tmp"
            echo "Download failed. Rerun: bash run_from_mac.sh jetson s1 collect" >&2
            return 1
        fi
    }
    case "$step" in
        collect) collect_s1; exit ;;
        convert)
            ssh -t "${ssh_opts[@]}" "$host" 'ls "$HOME/s1_pkgs/o2t"; cd "$HOME/MLB_Linpack_Experiments/s1_selection" && PYTHONPATH="$HOME/s1_pkgs/o2t" python3 -u make_torchscript.py'
            exit ;;
        smoke|calibrate) ;;
        *) usage ;;
    esac
    code=0
    ssh -t "${ssh_opts[@]}" "$host" "python3 -u ~/MLB_Linpack_Experiments/s1_selection/run_s1.py --phase $step" || code=$?
    collect_s1 || code=1
    exit "$code"
fi
if [[ "$action" == l1 ]]; then
    [[ $# == 3 ]] || usage
    step=$3
    archive="MLB_L1_${board}_results.tar.gz"
    collect_l1() {
        result_dir=${MLB_RETURN_DIR:-"$HOME/Downloads"}
        mkdir -p "$result_dir"
        local tmp
        tmp=$(mktemp "$result_dir/.MLB.XXXXXXXX") || return
        if ssh -T "${ssh_opts[@]}" "$host" "cat -- \"\$HOME/$archive\"" >"$tmp" &&
            gzip -t "$tmp" && mv "$tmp" "$result_dir/$archive"; then
            echo "Results: $result_dir/$archive"
        else
            rm -f "$tmp"
            echo "Download failed. Rerun: bash run_from_mac.sh $board l1 collect" >&2
            return 1
        fi
    }
    case "$step" in
        collect) collect_l1; exit ;;
        smoke|campaign|profile) ;;
        *) usage ;;
    esac
    sudo_cmd=''
    if [[ "$board" == pi ]]; then sudo_cmd='sudo -v &&'; fi
    code=0
    ssh -t "${ssh_opts[@]}" "$host" "$sudo_cmd python3 -u ~/MLB_Linpack_Experiments/l1_loop_ladder/run_l1.py $board --phase $step" || code=$?
    collect_l1 || code=1
    exit "$code"
fi
if [[ "$action" == d1 ]]; then
    [[ $# == 3 ]] || usage
    step=$3
    archive="MLB_D1_${board}_results.tar.gz"
    collect_d1() {
        result_dir=${MLB_RETURN_DIR:-"$HOME/Downloads"}
        mkdir -p "$result_dir"
        local tmp
        tmp=$(mktemp "$result_dir/.MLB.XXXXXXXX") || return
        if ssh -T "${ssh_opts[@]}" "$host" "cat -- \"\$HOME/$archive\"" >"$tmp" &&
            gzip -t "$tmp" && mv "$tmp" "$result_dir/$archive"; then
            echo "Results: $result_dir/$archive"
        else
            rm -f "$tmp"
            echo "Download failed. Rerun: bash run_from_mac.sh $board d1 collect" >&2
            return 1
        fi
    }
    case "$step" in
        collect) collect_d1; exit ;;
        smoke|campaign) ;;
        *) usage ;;
    esac
    sudo_cmd=''
    if [[ "$board" == pi ]]; then sudo_cmd='sudo -v &&'; fi
    code=0
    ssh -t "${ssh_opts[@]}" "$host" "$sudo_cmd python3 -u ~/MLB_Linpack_Experiments/d1_dataloader/run_d1.py $board --phase $step" || code=$?
    collect_d1 || code=1
    exit "$code"
fi
if [[ "$action" == t4 ]]; then
    [[ $# == 3 && "$board" == jetson ]] || usage
    step=$3
    case "$step" in
        reboot)
            ssh -t "${ssh_opts[@]}" "$host" 'sudo reboot' || true
            echo "Rebooting the Jetson. Next: bash run_from_mac.sh jetson t4 session"
            exit ;;
        build|smoke|session) archive="MLB_T4_${step}.tar.gz" ;;
        collect) archive="MLB_T4_session.tar.gz" ;;
        *) usage ;;
    esac
    collect_t4() {
        result_dir=${MLB_RETURN_DIR:-"$HOME/Downloads"}
        mkdir -p "$result_dir"
        local tmp
        tmp=$(mktemp "$result_dir/.MLB.XXXXXXXX") || return
        if ssh -T "${ssh_opts[@]}" "$host" "cat -- \"\$HOME/$archive\"" >"$tmp" &&
            gzip -t "$tmp" && mv "$tmp" "$result_dir/$archive"; then
            echo "Results: $result_dir/$archive"
        else
            rm -f "$tmp"
            echo "Download failed. Rerun: bash run_from_mac.sh jetson t4 collect" >&2
            return 1
        fi
    }
    if [[ "$step" == collect ]]; then collect_t4; exit; fi
    [[ "$step" == session ]] && wait_up
    code=0
    ssh -t "${ssh_opts[@]}" "$host" "python3 -u ~/MLB_Linpack_Experiments/t4_fp16/run_t4.py --phase $step" || code=$?
    collect_t4 || code=1
    exit "$code"
fi
if [[ "$action" == t1 ]]; then
    [[ $# == 3 ]] || usage
    step=$3
    archive="MLB_T1_pi_a2_results.tar.gz"   # amendment 2 folder (Pi)
    [[ "$board" == jetson ]] && archive="MLB_T1_jetson_a4_results.tar.gz"   # amendment 4 folder (Jetson)
    collect_t1() {
        result_dir=${MLB_RETURN_DIR:-"$HOME/Downloads"}
        mkdir -p "$result_dir"
        local tmp
        tmp=$(mktemp "$result_dir/.MLB.XXXXXXXX") || return
        if ssh -T "${ssh_opts[@]}" "$host" "cat -- \"\$HOME/$archive\"" >"$tmp" &&
            gzip -t "$tmp" && mv "$tmp" "$result_dir/$archive"; then
            echo "Results: $result_dir/$archive"
        else
            rm -f "$tmp"
            echo "Download failed. Rerun: bash run_from_mac.sh $board t1 collect" >&2
            return 1
        fi
    }
    case "$step" in
        collect) collect_t1; exit ;;
        smoke|campaign) ;;
        *) usage ;;
    esac
    sudo_cmd=''
    if [[ "$board" == pi ]]; then sudo_cmd='sudo -v &&'; fi
    code=0
    ssh -t "${ssh_opts[@]}" "$host" "$sudo_cmd python3 -u ~/MLB_Linpack_Experiments/t1_complete_task/run_t1.py $board --phase $step" || code=$?
    collect_t1 || code=1
    exit "$code"
fi
[[ $# -ge 3 && $# -le 4 ]] || usage
experiment=$3
operation=${4:-}
case "$experiment:$operation" in
    n1:train|n1:infer) ;;
    n3:|n3:train) operation=train ;;
    e5:|e5:train) [[ "$board" == jetson ]] || usage; operation=train ;;
    e2:|e2:infer) [[ "$board" == jetson ]] || usage; operation=infer ;;
    c1:|c1:train) [[ "$board" == jetson ]] || usage; operation=train ;;
    b1:train|b1:infer) [[ "$board" == pi ]] || usage ;;
    *) usage ;;
esac
archive="MLB_$(printf '%s' "$experiment" | tr '[:lower:]' '[:upper:]')_${board}_${operation}_results.tar.gz"
collect() {
    result_dir=${MLB_RETURN_DIR:-"$HOME/Downloads"}
    mkdir -p "$result_dir"
    local tmp
    tmp=$(mktemp "$result_dir/.MLB.XXXXXXXX") || return
    if ssh -T "${ssh_opts[@]}" "$host" "cat -- \"\$HOME/$archive\"" >"$tmp" &&
        gzip -t "$tmp" && mv "$tmp" "$result_dir/$archive"; then
        echo "Results: $result_dir/$archive"
    else
        rm -f "$tmp"
        echo "Download failed. Rerun: bash run_from_mac.sh $board collect $experiment $operation" >&2
        return 1
    fi
}
case "$action" in
    collect) collect ;;
    smoke|pilot|campaign)
        code=0
        onnx=${MLB_ONNX:-auto}
        [[ "$onnx" == auto || "$onnx" == off || "$onnx" == require ]] || usage
        sudo_cmd=''
        if [[ "$board" == pi ]]; then sudo_cmd='sudo -v &&'; fi
        ssh -t "${ssh_opts[@]}" "$host" "$sudo_cmd python3 -u ~/MLB_Linpack_Experiments/run.py $experiment $board $operation --phase $action --onnx $onnx" || code=$?
        if ! collect && [[ "$code" == 0 ]]; then code=1; fi
        exit "$code"
        ;;
    *) usage ;;
esac
