# Gemma USGS CP20→21 mount correction

Slurm steps `1103606.5977` and `1103606.5978` compared effective guest mount flags. Disabling the implicit home and current working directory mounts with `--no-mount home,cwd` restored read-only access for all eight protected paths. The corrected zero-card step `1103606.5979` independently verified 14 original CP20 files, 800 input rows and 397 framework files.

Run `python -B render.py --output NEW` from this package. The output includes the four members expected by the keeper and their manifest. Install the result into a distinct keeper directory and bind the original stage, its static preview, the worker, and current Slurm custody evidence through the existing keeper interface.

The renderer changes the pinned Apptainer prefix in the preview and in both keeper calls to the original owner. It keeps the entire mount list and compares the same geometry on the login and compute sides. The existing admission, holder receipt, resource, deadline, cleanup and single-update boundaries apply. The tests render the pinned owner's actual argument vector with synthetic host stat evidence. Actual GPU mount and training qualification remain pending.
