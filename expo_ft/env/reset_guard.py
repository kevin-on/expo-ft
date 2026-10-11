"""Reset-guard outcomes shared by WS and coordinators; no device imports."""


def guard_notice(result):
    if result['state'] == 'blocked':
        return 'Reset blocked: ' + result.get('message', 'joint home check failed') + '; reset explicitly to retry'
    if result['state'] == 'recovered':
        return 'Joint home recovered; start again after READY'
    return ''


class EpisodeStartCancelled(Exception):
    """A robot-local start cancellation, not a broken environment connection."""

    def __init__(self, result):
        self.result = result
        super().__init__(guard_notice(result))

