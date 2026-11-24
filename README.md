# Senior Design EmotiBit and assistance model

- EmotiBit-BLE contains the SDK snapshot, BLE firmware, and Python receiver.
- assistance_model contains the portable model and its Python inference code.

The model was trained on VitaStress lab tasks. The output is an experimental
assistance prompt. Live EmotiBit integration and PTSD episode detection
performance remain unverified.

To exercise the model without participant recordings:

    cd assistance_model
    python demo.py

The BLE decoder simulation runs from EmotiBit-BLE with:

    python receive.py --simulate

The verified board-specific bootloader, application, and partition images are
on the university drive in X:/SeniorDesign/EmotiBit-BLE/bench-build.
