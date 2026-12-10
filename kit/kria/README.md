# K1 on the Kria KV260

Reference layer at 666 and 1333 MHz, above idle and total energy. Protocol: `PROTOCOL_K1.md`.
Code under `src/` and the operands are the archived reference layer files, checked by SHA256 at start.

Run from the Mac, with the board free (nobody else logged in over SSH).

```bash
export KRIA_HOST=user@kria-host
# deploy
COPYFILE_DISABLE=1 tar --no-xattrs --exclude='__pycache__' --exclude='results' -C ~/Downloads -czf - kria |
  ssh "$KRIA_HOST" 'mkdir -p ~/MLB_Linpack_Experiments && tar -xzf - -C ~/MLB_Linpack_Experiments'
# smoke (about 2 minutes)
ssh -t "$KRIA_HOST" 'cd ~/MLB_Linpack_Experiments/kria && sudo -v && ~/mlb-venv/bin/python -u run_kria.py smoke'
scp "$KRIA_HOST":MLB_Linpack_Experiments/kria/results/k1_kria_smoke_latest.tar.gz .
# experiment (about 3 hours) inside tmux, so it survives a dropped connection
ssh -t "$KRIA_HOST" 'tmux new -s k1 "cd ~/MLB_Linpack_Experiments/kria && sudo -v && ~/mlb-venv/bin/python -u run_kria.py campaign; read -p finished"'
ssh -t "$KRIA_HOST" 'tmux attach -t k1'      # reattach; detach with Ctrl-b then d
scp "$KRIA_HOST":MLB_Linpack_Experiments/kria/results/k1_kria_campaign_latest.tar.gz .
```

Off-board test (no sudo, fake sensor and helper, any BLAS that provides `cblas.h`):
`MLB_KRIA_FAKE=1 MLB_KRIA_FAKE_FREQ=/tmp/f MLB_KRIA_FAKE_BUILD="-I<inc> -L<lib>" python3 run_kria.py smoke`.

Replay any K1 archive with no board (Python 3.10 or newer with numpy). It checks the archived runner against its
manifest hash, reruns that runner's analysis on the raw telemetry and compares with the archived `summary.json`:

```bash
python3 kit/kria/replay_k1.py data/raw/k1_kria/k1_kria_campaign_20261202T233731Z.tar.gz
```

K2 stopped in block 8 and wrote no `summary.json`. Its replay prints the seven paired block differences and
their intervals on six degrees of freedom, and checks them against the board's `block_slopes.csv`:

```bash
python3 kit/kria/replay_k2.py data/raw/k1_kria/k1r_kria_campaign_20261203T034139Z_incomplete.tar.gz
```

## K4: requests at a fixed period (PROTOCOL_K4.md)

Same board preparation as K3 (fresh boot, update timers stopped, benchmark FPGA app active, load below 0.3).
About 2 hours. Files: `run_k4.py`, `src/k4_periodic.cpp`, `PROTOCOL_K4.md`, hashes in `FREEZE_K4.sha256`.

```bash
cd ~/MLB_Linpack_Experiments/kria && sha256sum -c FREEZE_K4.sha256
sudo -v && ~/mlb-venv/bin/python -u run_k4.py smoke
tmux new -s k4 "cd ~/MLB_Linpack_Experiments/kria && sudo -v && ~/mlb-venv/bin/python -u run_k4.py experiment; read -p finished"
```
Archive: `results/k4_kria_experiment_latest.tar.gz`.

## K5: K4 repeated with a prioritized logger (PROTOCOL_K5.md)

```bash
cd ~/MLB_Linpack_Experiments/kria && sha256sum -c FREEZE_K5.sha256
sudo -v && ~/mlb-venv/bin/python -u run_k5.py smoke
tmux new -s k5 "cd ~/MLB_Linpack_Experiments/kria && sudo -v && ~/mlb-venv/bin/python -u run_k5.py experiment; read -p finished"
```
Archive: `results/k5_kria_experiment_latest.tar.gz`.
