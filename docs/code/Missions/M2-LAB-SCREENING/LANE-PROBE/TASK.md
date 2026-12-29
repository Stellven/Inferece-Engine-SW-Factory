# Bluezone Lab feedback for a single integration lane

The December 22 Lab assignment asks for a real CUDA compile and a short tokens-per-second measurement while the Actor can still revise its patch. Lab owns compilation and execution under the [existing source custody boundary](../../../../architecture/factory/LAB-MANAGER.md). This task leaves scheduler selection, formal ranking and release evaluation unchanged.

## SCREENING-IF-004@r1

The managed wave serves probes while its Controller runs. An integration Actor with the current `factory.lab_manager` kit calls [lane_probe](../../../../../jiuwenswarm/factory/ccs/lab_manager/LAB-MANAGER.md) with optional candidate settings, then polls the returned ID within that dispatch. The host chooses the task checkout and the Lab chooses the device, model and stock executable. A new source tree or effective request gets its own ID.

Results are advisory. The Actor may repair a failed build or revise a measured change. The normal delivery path retains sole responsibility for formal evaluation. Fresh and Release runs do not start this worker.
