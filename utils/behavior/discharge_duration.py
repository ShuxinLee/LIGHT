"""Conservative duration labels for the audited measurement_v1 schema."""
def duration_label(row: dict) -> dict:
    onset = row['onset']
    size = len(row['cohort'])
    if size < 2:
        return dict(status='EXCLUDED_SIZE', event=None)
    censors = row['censors']
    if censors:
        # In frozen v1, PHASE_CENSOR resolves every remaining identity in one
        # step, and observed_until is that step's start, not its end.
        if set(censors.values()) != {'PHASE_CENSOR'} or row['unresolved']:
            return dict(status='UNAVAILABLE_EARLIEST_CENSOR_TIME', event=None)
        exposure = row['observed_until'] - onset
        return dict(status='OK' if exposure > 0 else 'ZERO_EXPOSURE',
                    event=False, lower=exposure, upper=exposure, reason='PHASE_CENSOR')
    if len(row['crossings']) == size:
        intervals = list(row['crossings'].values())
        lo = max(t[0] for t in intervals) - onset
        hi = max(t[1] for t in intervals) - onset
        if not 0 <= lo < hi:
            raise ValueError('invalid completion interval')
        return dict(status='OK', event=True, lower=lo, upper=hi, reason='COMPLETE')
    if row['termination'] not in ('HORIZON', 'TRAJECTORY_END'):
        return dict(status='UNAVAILABLE_EARLIEST_CENSOR_TIME', event=None)
    exposure = row['observed_until'] - onset
    if exposure < 0:
        raise ValueError('negative exposure')
    return dict(status='OK' if exposure > 0 else 'ZERO_EXPOSURE', event=False,
                lower=exposure, upper=exposure, reason=row['termination'])
