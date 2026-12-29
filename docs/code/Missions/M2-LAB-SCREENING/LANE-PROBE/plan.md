# Implementation and verification

1. Add a bounded asynchronous operation to the Lab Manager Actor kit. Use the assigned Source Workbench and the existing source bundle with its Git base. Keep compiler work outside the native capsule call deadline.
2. Reuse the managed isolated builder, validated launch settings, Lab dispatcher and short decode sampler. Use a temporary compiler cache for this managed batch. Retain per-probe logs and timings under the wave's `lane-probes` directory.
3. Exercise the native capsule and dispatcher against scratch Git in CI. On Bluezone, bind the Workbench and Lab Manager to one isolated integration task. Introduce a controlled CUDA error, let an Actor use Lab feedback to correct it, then check the new receipt, both logs, short token sequences and lease cleanup.
