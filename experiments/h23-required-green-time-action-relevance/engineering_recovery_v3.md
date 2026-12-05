# H23 engineering recovery v3

The second analyzer invocation imported the B28 runner rather than its separate
read-only analyzer and therefore stopped with `AttributeError` before reading any
result. Recovery points the call to the correct analysis module and sets its frozen
sample expectation to H23's240 observations. No raw artifact, registered gate, or
scientific value changed.
