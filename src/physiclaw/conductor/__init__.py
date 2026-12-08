"""Compile and run phone playbooks as a turn producer for the agent.

The loader reads app packs. The route compiler turns their playbooks into steps
with page checks. On a wake, the driver resumes a saved walk or starts the
channel's boot playbook to select a task. Rehearsals use the same steps on the
phone. Offline replay uses recorded screen listings.
"""

# No re-exports: consumers import their module directly, so parse-only
# CLI paths never pay for the provider stack.
