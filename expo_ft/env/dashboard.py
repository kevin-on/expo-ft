"""Terminal helpers shared by evaluation and online training."""
import time


_KOREAN_KEYS = str.maketrans("ㅇㄹㄱㅅㅡㅂㄲㅆㅃ", "dfrtmqrtq")


def shortcut(key):
    """Map Korean two-set input to the same physical dashboard keys."""
    return key.lower().translate(_KOREAN_KEYS)


def home_status(result):
    """Recovery is a notice. Only a blocked robot needs an explicit reset."""
    state = result["state"]
    if state == "ready":
        return "READY", ""
    if state == "recovered":
        return "READY", result["message"]
    if state == "blocked":
        return "BLOCKED", result["message"]
    raise ValueError(f"Unknown joint home state: {state}")


def live_hz(step_times):
    times = step_times.copy()  # The worker can append during a redraw.
    if len(times) < 2:
        return None
    elapsed = time.monotonic() - times[0]  # Include the wait for the next step.
    return (len(times) - 1) / elapsed if elapsed > 0 else None


def draw(screen, lines):
    screen.erase()
    height, width = screen.getmaxyx()
    for y, line in enumerate(lines[:height]):
        screen.addnstr(y, 0, line, width - 1)
    screen.refresh()
