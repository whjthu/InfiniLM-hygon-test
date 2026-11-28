# MiniCPM CP2 AdamW identity CPU diagnostic v5

Original step 1103606.5609 observed one PEFT helper call, training mode, zero extra modules and 372 LoRA trainables. Swift's pinned PEFT branch constructs the wrapped class re-exported as swift.tuners.LoraConfig. The observer now requires that very class object and a strict PEFT-base subclass relationship. It records runtime MRO and verifies the original rank, alpha, dropout, bias, task type, activation and exact target regex fingerprint before entering the unchanged CPU optimizer diagnostics. If runtime targets differ from the saved regex, preserve the diagnostic failure and actual bounded projection.

Render with python -B bundle.py --output <new-dir>. Stage the seven rendered Python files and SOURCE_FILES.json at /approved/source using the same read-only v4 target mounts, DTK image and offline masks (all GPU visibility variables set to -1). New scope only, 1103606/f13r1n19, zero GRES, 4 CPU, 16 GiB, 240 s outer / 180 s inner. CLI:

    python3 -B /approved/source/probe.py --request <new-32hex> --node f13r1n19 --parent 1103606 --manifest-sha <rendered-manifest-sha>

Review native-training-activation.json even if later optimizer checks fail. A current CPU optimizer order and any agreement of moment shapes cannot recover historical unnamed checkpoint indexes. No model weights, forward, optimizer step or training authority are requested.
