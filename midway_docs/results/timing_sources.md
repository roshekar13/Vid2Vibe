# Sources for results/timing.json

- TestSuiteSeconds = 224: `~/vid2vibe_data/midway_e1/logs/pytest_midway.log`, last line "292 passed, 3 skipped in 224.29s" (CPU, 2026-11-17, run concurrently with TransNet V2 jobs).
- CutsMinutes = 59: background job that ran 4 TransNet V2 shards over the 300 benchmark videos printed "elapsed 3565 s" (4 CPU processes, partly concurrent with window preparation and ImageBind). Three videos had been processed earlier in timing checks (23.2 s + 15.1 s) and were skipped by the shards (skipped_existing = 1, 1, 1, 0).
