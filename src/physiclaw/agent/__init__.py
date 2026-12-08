"""Run phone-agent sessions in response to scheduled jobs and phone events.

The runtime polls hooks. On a wake, the engine selects a turn producer and
dispatches its tool calls. The LLM producer maintains its conversation, the layout
package stores learned screen geometry, and the trace package records sessions for
offline review.
"""
