# Darcy model selection record

Selection dataset: `darcy_m8_s0`  
Selection outcome: interpolation validation relative L2  
OOD results inspected for selection: **no**

| Candidate | Width | Modes | LR | Best validation L2 |
|---|---:|---:|---:|---:|
| FNO | 24 | 8 | 1e-3 | 0.0934 |
| FNO | 32 | 8 | 1e-3 | 0.0480 |
| FNO | 32 | 12 | 1e-3 | **0.0406** |
| FNO | 32 | 8 | 3e-4 | 0.1024 |

The FNO width-32, 12-mode, 1e-3 profile is frozen as practical-best v1.
No additional candidates will be introduced for the current pilot.

The U-Net architecture and learning rate remain fixed. It is retrained with
best-validation checkpointing so that comparison does not depend on the final
epoch of a fluctuating training trace.

