# H23 engineering recovery v2

After all30 registered branches completed, the first analyzer invocation exited
before reading results because the standalone script did not insert the repository
root into `sys.path`. No result, pair, seed, metric, gate, or registration was
changed. Recovery adds only the standard repository-root import setup and reruns
the frozen analysis on all original branch artifacts.
