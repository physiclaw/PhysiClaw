"""Define the shared settings, expected actions, and errors for the offline phone
workflow.
"""

HOST = "127.0.0.1"
MODEL = "dryrun"
KEY = "physiclaw-dryrun-local"
CAPTURE_SIZE = (960, 720)
# Both sessions run real CPU vision on each observation, including on small desktops.
SESSION_SECONDS = 240
WORKFLOW_TIMEOUT_SECONDS = 2 * SESSION_SECONDS + 60
PHONE_ACTIONS = (
    "peek",
    "tap",
    "update_progress",
    "tap",
    "create_job",
    "sequence",
    "append_log",
    "read_logs",
    "tap",
    "sequence",
    "go_back",
    "home_screen",
    "update_progress",
    "end_session",
)
DAILY_ACTIONS = (
    "peek",
    "tap",
    "append_log",
    "home_screen",
    "finish_job",
    "end_session",
)


class DryRunError(RuntimeError):
    """A scenario step failed or did not produce the expected result."""
