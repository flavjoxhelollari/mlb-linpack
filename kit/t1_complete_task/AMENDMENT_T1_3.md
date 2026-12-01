# T1 amendment 3 (18 November 2026, after amendment 2)

Companion to `PROTOCOL_T1.md` and `AMENDMENT_T1_2.md`, both unchanged. Endpoints, forecasts, decision
rules, quality gate, external load rule and analysis are unchanged.

## What happened

The outside load on the Jetson between 14:16 and 14:32 was an operating system upgrade, run in a second
SSH session on the `macc` account from another laptop on the lab network
(`/var/log/apt/history.log`: `apt upgrade --fix-missing`, 14:18:30 to 14:30:47, ended with a dpkg
error; then `dpkg --configure nvidia-l4t-kernel` at 14:32). The board then rebooted, about 15:00.

About 200 Ubuntu packages changed, among them `libc6` 2.35-0ubuntu3.15 to 3.18, `systemd` 249.11-0ubuntu3.22
to 3.23, `libssl3`, `openssh`, `tailscale` and `snapd`. The kernel (5.15.148-tegra) and L4T (R36.4.3) are
the same as on 6 November. No CUDA, cuDNN or PyTorch package is in the upgrade list.

Jetson T1 blocks 1 to 4 ran before the upgrade, so any rerun block would run on a different userspace.
The C library is used by every process in the test.

## Decision

All eight Jetson blocks run again in a new folder, `~/MLB_T1_jetson_a3`, on the upgraded state, with the
same orders, inputs, worker, machinery and external load rule, after an unscored smoke block. The first
folder blocks 1 to 4 are not scored. They are reported as a comparison across the upgrade: same rows,
same orders, before and after.

The runner now also freezes the board's software state in `inputs.json`: kernel, C library, OS release,
L4T release and the versions of `libc6`, `systemd` and the NVIDIA packages. A launch on a changed state
then fails the freeze instead of mixing states.

The Pi stays on amendment 2 (blocks 7 and 8 in `~/MLB_T1_pi_a2`) unless its own apt log shows a change
during the campaign, in which case the same decision applies to the Pi.

Every T1 Jetson result from before the upgrade (N1, X1 and the reference campaigns) stays valid for its
own software state. The paper states the software state of each campaign.
