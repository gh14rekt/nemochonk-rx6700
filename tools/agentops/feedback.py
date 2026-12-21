"""Remove only the measured duration from a complete unittest text footer.

This changes model feedback, never the stored raw tool result or the oracle.
The nonnumeric '?' marker denotes an omitted measurement, not a chosen time.
"""
import re


POLICY = 'unittest-elapsed-v1'
_COUNT = r'(?:0|[1-9][0-9]*)'
_INFO = r'(?:failures|errors|skipped|expected failures|unexpected successes)=[1-9][0-9]*'
_FOOTER = re.compile(
    r'(?m)^-{70}\nRan (?P<count>' + _COUNT + r') (?P<noun>tests?) in '
    r'(?P<elapsed>' + _COUNT + r'\.[0-9]{3})s\n\n'
    r'(?P<status>OK|FAILED)(?: \((?P<info>' + _INFO + r'(?:, ' + _INFO + r')*)\))?\n?\Z')
_INFO_ORDER = ('failures', 'errors', 'skipped', 'expected failures', 'unexpected successes')


def unittest_elapsed(text):
    """Return (feedback, replacements); leave incomplete/nonstandard text exact.

    Require the standard separator, count/plural, fixed-three-decimal seconds,
    blank line and complete terminal outcome. Only the decimal duration changes.
    A bounded/truncated excerpt without that full footer remains unmodified.
    """
    match = _FOOTER.search(text)
    if match is None or match['noun'] != ('test' if match['count'] == '1' else 'tests'):
        return text, 0
    names = [item.rsplit('=', 1)[0] for item in match['info'].split(', ')] if match['info'] else []
    if names != [name for name in _INFO_ORDER if name in names]:
        return text, 0
    failed = any(name in names for name in ('failures', 'errors', 'unexpected successes'))
    if failed != (match['status'] == 'FAILED'):
        return text, 0
    lo, hi = match.span('elapsed')
    return text[:lo] + '?' + text[hi:], 1


def shell_feedback(result):
    """Copy the already capped view; preserve exit/error/truncation information."""
    visible = dict(result)
    counts = {'stdout': 0, 'stderr': 0}
    for stream in counts:
        if stream in visible:
            visible[stream], counts[stream] = unittest_elapsed(visible[stream])
    return visible, {'policy': POLICY, 'replacements': counts}
