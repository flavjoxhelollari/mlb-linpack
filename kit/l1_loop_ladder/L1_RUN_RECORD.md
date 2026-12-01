# L1 run record

Written 2026-11-30 after acquisition. Not part of the frozen protocol.

- Pi: smoke attempt 1 failed the core rail rule (first process at 1.64 W core against 0.79 W on the retry,
  load from outside the test). Attempt 2 passed. Campaign: 8 blocks, each on its first attempt. Profile
  after the campaign.
- Jetson: campaign interrupted by SIGHUP (SSH session closed) during block 6 attempt 1. The profile phase
  then ran between blocks 5 and 6, not after the campaign as the protocol states. It measures no energy and
  held the device lock, so no scored process overlapped it. The campaign resumed in the same boot; block 6
  passed on attempt 2; blocks 7 and 8 on attempt 1.
- Observed loop durations: shortest 4.93 s (Pi) and 5.65 s (Jetson), below the 6 s pilot target because
  the blocks ran faster than the pilot. At least 49 samples per loop.
- Analysis: analyze_l1.py byte identical to the frozen copy in each results folder.
