"""D0 downstream evaluation protocol.

Modules
  pools          task pools, frame ids, graph / sidecar path resolution
  splits         split-file generation and loading
  period_labels  Tx / Ty / Ttheta from OpenSees ModalAnalysisReport.txt
  metrics        whole-set metrics, epoch selection, config selection
  normalization  train-only input / target constants
  variants       input variants: original, corrected, p1b
  data           graph loading and dataset building per task
  models         vectorised downstream models (same math as Models/model.py)
  trainer        training loop with validation-only epoch selection
  record         run-record writing
"""
