"""Terminal helpers shared by evaluation and online training."""
import time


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
