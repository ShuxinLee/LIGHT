"""Exhaustive four-location phase alternatives for the registered pilot."""
RANKS = (0, 5, 10, 15)
MODES = ('capture',) + tuple(f'rank{r}_{a}' for r in RANKS for a in (1, 2, 3))


def decode_mode(mode: str) -> tuple[int, int]:
    if mode in ('capture', 'control'):
        return 0, 0
    if not mode.startswith('rank'):
        raise ValueError(mode)
    parts = mode[4:].split('_')
    if len(parts) > 2:
        raise ValueError(mode)
    rank, offset = int(parts[0]), int(parts[1]) if len(parts) == 2 else 1
    if rank not in RANKS or offset not in (1, 2, 3):
        raise ValueError(mode)
    return rank, offset
