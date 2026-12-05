# H32B1 source import environment recovery1

The original registration/output remains frozen and FAILED. Its software.log
contains only `No SUMO in environment path`; no unittest method ran. Source
native PPO imports agent/world modules which require SUMO_HOME even without a
world instance. This is an import-engineering failure, not model evidence.

Change ONLY the source launch environment: SUMO_HOME=/usr/share/sumo,
OMP_NUM_THREADS=1 and MKL_NUM_THREADS=1. No simulator is invoked. New exclusive
output and registration inherit every H32B1/H32A hash, the SAME30 new fixtures,
39 regressions, seed32105,1024/64/4 epochs and timeout240s. No source/test/model/
coefficient/gate edits. Preserve the old failure fragment. The new reviewer
sets the same environment then calls the exact original independent arithmetic
review on the new registration. Runtime library identity remains frozen.

PASS is source-interface evidence only, not complete H32B engineering, physical
safety or control benefit. Live32101/32102 and screen/heldouts stay unauthorized.
