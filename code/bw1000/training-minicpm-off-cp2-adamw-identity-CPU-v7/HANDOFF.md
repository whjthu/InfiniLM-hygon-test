# MiniCPM CP2 AdamW identity CPU diagnostic v7

The original .5623 v6 qualified the complete module target equivalence and 372 saved/current adapter names and shapes. It failed at the original Swift create_optimizer delegation because the lightweight diagnostic Trainer allocated with object.__new__ had no optimizer_callback.

V7 restores only the observed constructor assignment. It pins the installed Swift mixin, package re-export, default registry and callback base. The actual create_optimizer globals must identify that same registry and callback class. The callback must delegate to the actual pinned Transformers Trainer and run with the exact saved null Swift optimizer preference and AdamW Torch settings. There is no replacement optimizer, no consuming training data, no forward and no update. Prior v6 target equivalence gates and current native/Accelerate optimizer inspection remain in force. Historical original index-to-name mapping remains unknown because the file does not serialize names.

Render with python -B bundle.py --output NEW. Stage nine Python files and SOURCE_FILES.json using the same v6 no-device/no-network image, source/bind mode and local environment. Use an independently fresh CPU-only scope. The command keeps the ordinary Python sibling module path:

    python3 -B /approved/source/probe.py --request <fresh-32hex> --node f13r1n19 --parent 1103606 --manifest-sha <new-rendered-manifest-sha>

Check swift_optimizer_callback, actual_TYPE and actual_ORDER separately. V6 original .5623 result SHA f62a68b9c3ddd56f2288b74ecb1491340d74836f1faf977292315993861ad945 and semantic SHA 29f95cfc789b7fd4eef5893a78a5fe0085d538242ad370c0716aa46b839d7b07 are retained.
