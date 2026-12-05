# SOTL interface-only local recovery

Original smoke_v1 preserved: fails because test() calls load_model on a rule-based
agent with no such method. Add no-op load_model to an isolated runtime subclass,
without changing SOTL actions, thresholds, rewards or routes. New alias/output;
rerun SOTL only,seed1101,same600s test. No changes to other results or core files.
Pass original smoke checks. If another interface fails, retain traceback and do
not identify SOTL failure as performance evidence.
