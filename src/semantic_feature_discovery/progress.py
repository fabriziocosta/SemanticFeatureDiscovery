"""Optional tqdm helpers for verbose estimator progress reporting."""


class _SilentProgress:
    def __init__(self):
        self.n = 0

    def update(self, amount=1):
        self.n += amount

    def set_postfix(self, *args, **kwargs):
        pass

    def set_postfix_str(self, *args, **kwargs):
        pass

    def close(self):
        pass


def progress_bar(*, total, desc, unit="it", enabled=False):
    """Create a tqdm bar when enabled and installed; otherwise return a no-op."""
    if enabled:
        try:
            from tqdm.auto import tqdm
        except ImportError:
            return _SilentProgress()
        return tqdm(total=total, desc=desc, unit=unit)
    return _SilentProgress()


def progress_iter(iterable, *, desc, unit="it", enabled=False):
    """Wrap an iterable in tqdm only when verbose reporting is enabled."""
    if enabled:
        try:
            from tqdm.auto import tqdm
        except ImportError:
            return iterable
        return tqdm(iterable, desc=desc, unit=unit)
    return iterable
